# omr_bridge/pdf_vectors.py
"""[v11.0] PDF에 도형 그대로 들어 있는 이음줄·쐐기를 읽는다(MuseScore 등 악보 프로그램이 만든 PDF).

이음줄은 '바깥쪽 곡선 하나 + 되돌아오는 곡선 하나'로 된 닫힌 도형이고, 쐐기는 세 점을 잇는 꺾은 선이다. 그림에서 따라가며 짐작할 필요 없이
양 끝과 휜 모양을 정확히 안다. 오선·기둥처럼 다른 뜻의 선과 헷갈리지 않도록 도형의 짜임까지 맞는 것만 받는다."""
import ctypes

import numpy as np


def _bez(p, n=24):
    t = np.linspace(0, 1, n)[:, None]
    p = np.asarray(p, float)
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]


def read_page(pdf_path, page_index, dpi, x0, y0):
    """{'slurs': [{curve, poly, above}], 'hairpins': [{x1, x2, kind, top, bot}]} — 인식 좌표(그림 화소)"""
    import pypdfium2 as pdfium
    import pypdfium2.raw as R
    from .pdf_glyphs import _LOCK
    S = dpi / 72.0
    out = {"slurs": [], "hairpins": [], "vlines": [], "hlines": [], "beams": [], "tupb": [], "tupw": [], "dashed": [], "vdash": [], "lines": []}
    lines = []
    with _LOCK:
        pg = pdfium.PdfDocument(pdf_path)[page_index]
        H = pg.get_size()[1]
        mt = R.FS_MATRIX()
        for o in pg.get_objects(max_depth=1):
            if o.type != R.FPDF_PAGEOBJ_PATH:
                continue
            n = R.FPDFPath_CountSegments(o.raw)
            if not 2 <= n <= 14:
                continue
            kinds, pts = "", []
            x, y = ctypes.c_float(), ctypes.c_float()
            for i in range(n):
                s = R.FPDFPath_GetPathSegment(o.raw, i)
                kinds += {R.FPDF_SEGMENT_LINETO: "L", R.FPDF_SEGMENT_BEZIERTO: "C", R.FPDF_SEGMENT_MOVETO: "M"}.get(R.FPDFPathSegment_GetType(s), "?")
                R.FPDFPathSegment_GetPoint(s, ctypes.byref(x), ctypes.byref(y))
                pts.append((x.value, y.value))
            if not R.FPDFPageObj_GetMatrix(o.raw, ctypes.byref(mt)):
                continue
            pts = [((mt.a * a + mt.c * b + mt.e) * S - x0, (H - (mt.b * a + mt.d * b + mt.f)) * S - y0) for a, b in pts]
            if kinds in ("MCCCCCC", "MCCCCCCL"):
                a, b = pts[0:4], [pts[3], pts[4], pts[5], pts[6]]
                w = abs(a[3][0] - a[0][0])
                if w < 0.06 * S * 72 / 2.54 / 10 or np.hypot(b[3][0] - a[0][0], b[3][1] - a[0][1]) > 0.1 * w + 2:
                    continue
                c = [((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0) for p, q in zip(a, b[::-1])]
                if c[0][0] > c[3][0]:
                    c = c[::-1]
                q = _bez(c, max(16, int(w / 6)))
                if np.any(np.diff(q[:, 0]) <= 0):
                    continue
                mid = q[len(q) // 2][1]
                thick = np.abs(_bez(a, 9)[4] - _bez(b[::-1], 9)[4]).max()
                if thick > 0.25 * w:
                    continue
                out["slurs"].append({"curve": tuple(float(v) for p in c for v in p), "poly": [(float(u), float(v)) for u, v in q],
                                     "above": bool(mid < (c[0][1] + c[3][1]) / 2.0)})
            elif kinds == "MLL" and (abs(pts[0][0] - pts[1][0]) < 0.8) != (abs(pts[2][0] - pts[1][0]) < 0.8):   # 잇단음 괄호의 한쪽: 갈고리 + 가로획
                k, far = pts[1], (pts[2] if abs(pts[0][0] - pts[1][0]) < 0.8 else pts[0])
                out["tupb"].append((min(k[0], far[0]), max(k[0], far[0]), (k[1] + far[1]) / 2.0, "l" if k[0] < far[0] else "r"))
            elif kinds == "MLL":
                p, t, q = pts
                w = abs(p[0] - t[0])
                if abs(p[0] - q[0]) < 0.02 * w + 1 and w > 4 and 1 < abs(p[1] - q[1]) < 0.9 * w and abs((p[1] + q[1]) / 2.0 - t[1]) < 0.3 * abs(p[1] - q[1]) + 1:
                    hi, lo = min(p[1], q[1]), max(p[1], q[1])
                    if t[0] < p[0]:
                        out["hairpins"].append({"kind": "cresc", "x1": t[0], "x2": p[0], "top": (t[1], hi), "bot": (t[1], lo)})
                    else:
                        out["hairpins"].append({"kind": "decresc", "x1": p[0], "x2": t[0], "top": (hi, t[1]), "bot": (lo, t[1])})
            elif kinds == "MLLL" and _stroked(R, o.raw) and abs(pts[0][0] - pts[1][0]) < 0.8 and abs(pts[2][0] - pts[3][0]) < 0.8 and abs(pts[2][0] - pts[1][0]) > 20 \
                    and abs(abs(pts[0][1] - pts[1][1]) - abs(pts[3][1] - pts[2][1])) < 2 and 2 < abs(pts[0][1] - pts[1][1]) < 40:
                w = ctypes.c_float()                          # [v11.30] 한 획으로 그은 잇단음 괄호(갈고리-가로획-갈고리). 빔이 아니다
                R.FPDFPageObj_GetStrokeWidth(o.raw, ctypes.byref(w))
                out["tupw"].append((tuple((float(a), float(b)) for a, b in pts), float(w.value * (abs(mt.a * mt.d - mt.b * mt.c) ** 0.5) * S)))
            elif kinds in ("MLLL", "MLLLL"):                 # 빔: 양 끝이 세로로 선 평행사변형
                q = sorted(pts[:4])
                (xa, ya), (xb, yb), (xc, yc), (xd, yd) = q
                th0, th1 = abs(yb - ya), abs(yd - yc)
                if abs(xa - xb) < 0.6 and abs(xc - xd) < 0.6 and xc - xa > 3 and min(th0, th1) > 1.5 and abs(th0 - th1) < 0.25 * max(th0, th1) and xc - xa < 6000 \
                        and max(th0, th1) < 40 and abs((yc + yd) - (ya + yb)) < 2.0 * (xc - xa):
                    out["beams"].append((xa, (ya + yb) / 2.0, xc, (yc + yd) / 2.0, (th0 + th1) / 2.0))
            elif kinds == "ML":
                w = ctypes.c_float()
                R.FPDFPageObj_GetStrokeWidth(o.raw, ctypes.byref(w))
                lw = float(w.value * (abs(mt.a * mt.d - mt.b * mt.c) ** 0.5) * S)
                if abs(pts[0][0] - pts[1][0]) < 0.6 and abs(pts[0][1] - pts[1][1]) > 6:
                    out["vlines"].append((pts[0][0], min(pts[0][1], pts[1][1]), max(pts[0][1], pts[1][1]), lw))
                    k = R.FPDFPageObj_GetDashCount(o.raw)
                    if k >= 2:                                # [v11.30] 점선·파선 세로줄(마디선)
                        da = (ctypes.c_float * k)()
                        R.FPDFPageObj_GetDashArray(o.raw, da, k)
                        sc = abs(mt.a * mt.d - mt.b * mt.c) ** 0.5 * S
                        out["vdash"].append((pts[0][0], min(pts[0][1], pts[1][1]), max(pts[0][1], pts[1][1]), lw, float(da[0] * sc), float(da[1] * sc)))
                elif abs(pts[0][1] - pts[1][1]) < 0.6 and R.FPDFPageObj_GetDashCount(o.raw) >= 2:
                    k = R.FPDFPageObj_GetDashCount(o.raw)
                    da = (ctypes.c_float * k)()
                    R.FPDFPageObj_GetDashArray(o.raw, da, k)
                    sc = abs(mt.a) * S
                    out["dashed"].append((min(pts[0][0], pts[1][0]), max(pts[0][0], pts[1][0]), pts[0][1], lw, float(da[0] * sc), float(da[1] * sc)))
                elif abs(pts[0][1] - pts[1][1]) < 0.6:
                    out["hlines"].append((min(pts[0][0], pts[1][0]), max(pts[0][0], pts[1][0]), pts[0][1], lw))
                elif np.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) > 20:
                    k, da = R.FPDFPageObj_GetDashCount(o.raw), (ctypes.c_float * 8)()
                    if 2 <= k <= 8:
                        R.FPDFPageObj_GetDashArray(o.raw, da, k)
                    sc = abs(mt.a * mt.d - mt.b * mt.c) ** 0.5 * S
                    out["lines"].append((*min(pts), *max(pts), lw, float(da[0] * sc) if k >= 2 else 0.0, float(da[1] * sc) if k >= 2 else 0.0))
                (a, b), (c, d) = sorted(pts)
                if c - a > 12 and 0 < abs(d - b) < 0.12 * (c - a):
                    lines.append((a, b, c, d))
    used = set()                                             # 줄 끝에서 끊긴 쐐기: 벌어지는(모이는) 두 선
    for i, p in enumerate(lines):
        for j in range(i + 1, len(lines)):
            q = lines[j]
            if i in used or j in used or abs(p[0] - q[0]) > 2 or abs(p[2] - q[2]) > 2:
                continue
            t, b = (p, q) if p[1] + p[3] < q[1] + q[3] else (q, p)
            g0, g1 = b[1] - t[1], b[3] - t[3]
            if min(g0, g1) < 0 or max(g0, g1) > 0.5 * (p[2] - p[0]) + 20 or abs(g0 - g1) < 0.5 or (t[3] - t[1]) * (b[3] - b[1]) > 0:
                continue
            used |= {i, j}
            out["hairpins"].append({"kind": "cresc" if g1 > g0 else "decresc", "x1": t[0], "x2": t[2], "top": (t[1], t[3]), "bot": (b[1], b[3])})
    return out


def _cx(e):
    return e.src_bbox[0] + e.src_bbox[2] / 2.0


def _cy(e):
    return e.src_bbox[1] + e.src_bbox[3] / 2.0


def _system(groups, y):
    best = None
    for sid, grp in (groups or {}).items():
        if not grp:
            continue
        d = grp[0][0] - y if y < grp[0][0] else y - grp[-1][4] if y > grp[-1][4] else 0.0
        if best is None or d < best[0]:
            best = (d, sid)
    return best[1] if best else None


def _tip(score_notes, x, y, il, side, curve_above):
    """곡선 끝 (x, y)에 가장 어울리는 음: 가로로 머리 폭 안팎, 세로로 머리나 기둥 끝에서 가까운 것"""
    best = None
    for m, e in score_notes:
        dx = abs(_cx(e) - x)
        if dx > 1.7 * il:
            continue
        ys = [_cy(e)] + ([v for v in e.src_stem[1:3]] if e.src_stem else [])
        dy = min(abs(v - y) for v in ys)
        if dy > 7 * il:
            continue
        c = dx + 0.45 * dy + (0.0 if (_cy(e) > y) == curve_above or abs(_cy(e) - y) < 0.6 * il else 0.8 * il)
        if best is None or c < best[0]:
            best = (c, m, e)
    return best


def sync_slurs(score, vec, groups):
    """도형으로 읽은 이음줄만 남긴다: 같은 것은 곡선을 바꿔 끼우고, 빠진 것은 넣고, 도형이 없는 것은 지운다. 반환: 수"""
    from score.model import Arc
    by = {}
    for m in score.measures:
        for e in m.elements:
            e.half_arcs = None
            if e.kind == "note" and e.src_bbox:
                by.setdefault(m.system, []).append((m, e))
    old = list(score.arcs)
    new, halves, floats = [], [], []
    for v in vec["slurs"]:
        c = v["curve"]
        sid = _system(groups, (c[1] + c[7]) / 2.0)
        ns = by.get(sid) or []
        if not ns:
            continue
        il = (groups[sid][0][4] - groups[sid][0][0]) / 4.0
        a, b = _tip(ns, c[0], c[1], il, -1, v["above"]), _tip(ns, c[6], c[7], il, 1, v["above"])
        if a and b and a[2] is b[2]:
            if abs(_cx(a[2]) - c[0]) < abs(_cx(b[2]) - c[6]):
                b = None
            else:
                a = None
        first, last = min(_cx(e) for _m, e in ns), max(_cx(e) for _m, e in ns)
        if a and b:
            s, t = a[2], b[2]
            if _cx(t) <= _cx(s):
                continue
            same = (s.step, s.octave) == (t.step, t.octave) and s.staff_no == t.staff_no
            between = any(_cx(s) + 0.6 * il < _cx(e) < _cx(t) - 0.6 * il and e.staff_no == s.staff_no and e.voice_no == s.voice_no for _m, e in ns)
            kind = "tie" if same and not between and max(abs(_cy(s) - c[1]), abs(_cy(t) - c[7])) < 1.6 * il else "slur"
            if not same and kind == "slur" and max(abs(_cy(s) - c[1]), abs(_cy(t) - c[7])) < 1.6 * il:      # 화음: 같은 음끼리 잇는 붙임줄인가
                ms = [e for _m, e in ns if abs(_cx(e) - _cx(s)) < 0.9 * il and e.staff_no == s.staff_no]
                mt = [e for _m, e in ns if abs(_cx(e) - _cx(t)) < 0.9 * il and e.staff_no == t.staff_no]
                pr = [(abs(_cy(p) - c[1]) + abs(_cy(q) - c[7]), p, q) for p in ms for q in mt if (p.step, p.octave) == (q.step, q.octave)
                      and p.voice_no == s.voice_no or (p.step, p.octave) == (q.step, q.octave) and len(ms) > 1]
                pr = [z for z in pr if z[0] < 1.6 * il]
                if pr and not between:
                    _z, s, t = min(pr, key=lambda z: z[0])
                    kind = "tie"
            arc = next((o for o in old if o.start is s and o.stop is t and o.kind == kind), None) or Arc(start=s, stop=t, kind=kind)
            arc.src_curve, arc.src_poly = c, v["poly"]
            arc.src_curve_a = arc.src_curve_b = arc.src_poly_a = arc.src_poly_b = None
            arc.above = arc.src_above = v["above"]
            if not any(o is arc for o in new):
                new.append(arc)
        elif a or b:
            h = (a or b)[2]
            side = "out" if a else "in"
            if (side == "out" and c[6] < last - 0.5 * il) or (side == "in" and c[0] > first + 0.5 * il):
                # 가운데에서 한쪽 음을 찾지 못했다 — 곡선은 그대로 그리되 한쪽 음에만 단다
                pass
            halves.append((sid, h.staff_no, side, v, h))
        else:                                                 # [v11.20] 음에서 멀리 떨어져 떠 있는 이음줄(Ich will meine Seele tauchen 18마디): 모양만 그대로 그린다
            h = min((e for _m, e in ns), key=lambda e: abs(_cx(e) - c[0]) + 0.3 * abs(_cy(e) - c[1]))
            floats.append((h, v))
    done = set()
    sids = sorted(groups)
    for i, sid in enumerate(sids[:-1]):                      # 줄 끝에서 나간 것과 다음 줄 머리로 들어온 것: 보표·방향이 같고 수가 같으면 위에서부터 짝짓는다
        nx = sids[i + 1]
        for sn in range(1, len(groups[sid]) + 1):
            for ab in (True, False):
                o = sorted((h for h in halves if h[0] == sid and h[1] == sn and h[2] == "out" and h[3]["above"] == ab), key=lambda h: h[3]["curve"][7])
                n = sorted((h for h in halves if h[0] == nx and h[1] == sn and h[2] == "in" and h[3]["above"] == ab), key=lambda h: h[3]["curve"][1])
                if not o or len(o) != len(n):
                    continue
                for p, q in zip(o, n):
                    s, t = p[4], q[4]
                    kind = "tie" if (s.step, s.octave) == (t.step, t.octave) and abs(_cy(s) - p[3]["curve"][1]) < 25 and abs(_cy(t) - q[3]["curve"][7]) < 25 else "slur"
                    arc = next((z for z in old if z.start is s and z.stop is t and z.kind == kind), None) or Arc(start=s, stop=t, kind=kind)
                    arc.src_curve = arc.src_poly = None
                    arc.src_curve_a, arc.src_poly_a, arc.src_curve_b, arc.src_poly_b = p[3]["curve"], p[3]["poly"], q[3]["curve"], q[3]["poly"]
                    arc.no_half_a = arc.no_half_b = False
                    arc.above = arc.src_above = ab
                    new.append(arc)
                    done |= {id(p), id(q)}
    for h in halves:
        if id(h) not in done:
            e = h[4]
            e.half_arcs = list(e.half_arcs or []) + [{"curve": h[3]["curve"], "poly": h[3]["poly"], "above": h[3]["above"], "side": h[2]}]
    for e, v in floats:
        e.half_arcs = list(e.half_arcs or []) + [{"curve": v["curve"], "poly": v["poly"], "above": v["above"], "side": "out"}]
    score.arcs[:] = new
    for m in score.measures:
        for e in m.elements:
            e.tie_start = e.tie_stop = e.slur_start = e.slur_stop = False
    for a in new:
        if a.kind == "tie":
            a.start.tie_start = a.stop.tie_stop = True
        else:
            a.start.slur_start = a.stop.slur_stop = True
    return len(new) + len(halves) + len(floats)


def sync_hairpins(score, vec, groups):
    from score.model import Hairpin
    keep = [h for h in score.hairpins if getattr(h, "text", None)]
    for v in vec["hairpins"]:
        y = (v["top"][0] + v["top"][1] + v["bot"][0] + v["bot"][1]) / 4.0
        sid = _system(groups, y)
        if sid is None:
            continue
        sn = min(range(1, len(groups[sid]) + 1), key=lambda k: max(groups[sid][k - 1][0] - y, y - groups[sid][k - 1][4], 0))
        es = [e for m in score.measures if m.system == sid for e in m.elements if e.src_bbox and not e.is_grace]
        es = [e for e in es if e.staff_no == sn] or es
        if not es:
            continue
        s, t = min(es, key=lambda e: abs(_cx(e) - v["x1"])), min(es, key=lambda e: abs(_cx(e) - v["x2"]))
        h = Hairpin(start=s, stop=t, kind=v["kind"], auto=True, x1=float(v["x1"]), x2=float(v["x2"]), y=float(y),
                    h=float(max(v["bot"][0] - v["top"][0], v["bot"][1] - v["top"][1])))
        h.lines = tuple(float(z - y) for z in (*v["top"], *v["bot"]))
        keep.append(h)
    score.hairpins[:] = keep
    return len(keep)


_OTT = {0xE510: ("8", 0), 0xE511: ("8", 1), 0xE51C: ("8", -1), 0xE512: ("8", -1), 0xE513: ("8", -1), 0xE514: ("15", 0), 0xE515: ("15", 1), 0xE51D: ("15", -1)}


def sync_ottavas(score, groups):
    """옥타브 표시: 표준 번호의 8·8va·15 글자와 그 오른쪽의 점선. 줄에 걸린 음은 소리가 한 옥타브 달라진다. 반환: 수(글자가 없으면 None)"""
    gl, vec = score._glyphs or [], score._vectors
    marks = [g for g in gl if g.get("code") in _OTT]
    if not marks:
        return None
    out = []
    staves = [(sid, sn, ys) for sid, grp in sorted((groups or {}).items()) for sn, ys in enumerate(grp, 1)]
    if not staves:
        return None
    il = (staves[0][2][4] - staves[0][2][0]) / 4.0
    for g in marks:
        num, way = _OTT[g["code"]]
        gx0, gx1, gy0, gy1 = (float(g[k]) for k in ("x0", "x1", "y0", "y1"))
        ln = min((d for d in vec["dashed"] if -0.5 * il < d[0] - gx1 < 3.5 * il and gy0 - 0.6 * il < d[2] < gy1 + 0.6 * il), key=lambda d: d[0], default=None)
        x2, y = (ln[1], ln[2]) if ln else (gx1, (gy0 + gy1) / 2.0)
        hk = None
        if ln:
            hk = next((v for v in vec["vlines"] if abs(v[0] - x2) < 0.5 * il and v[2] - v[1] < 3 * il and (abs(v[1] - y) < 0.3 * il or abs(v[2] - y) < 0.3 * il)), None)
            if hk and not way:
                way = 1 if abs(hk[1] - y) < 0.3 * il else -1
        cy = (gy0 + gy1) / 2.0
        below = min((s for s in staves if s[2][0] > cy), key=lambda s: s[2][0], default=None)
        above = max((s for s in staves if s[2][4] < cy), key=lambda s: s[2][4], default=None)
        if not way:
            way = 1 if below and (not above or below[2][0] - cy <= cy - above[2][4]) else -1
        t = below if way > 0 else above
        if t is None:
            continue
        cx = lambda e: e.src_bbox[0] + e.src_bbox[2] / 2.0
        ns = sorted((e for m in score.measures if m.system == t[0] for e in m.elements if e.kind == "note" and e.staff_no == t[1] and e.src_bbox and gx0 - 0.8 * il <= cx(e) <= x2 + 0.15 * il), key=cx)
        if not ns:
            continue
        poly = [([(px + gx0 - gx0, py + gy0 - y) for px, py in p], False) for p in g.get("poly") or []] + [([(px, py + gy0 - y) for px, py in p], True) for p in g.get("holes") or []]
        if ln:
            h, x = ln[3] / 2.0, ln[0]
            while x < x2 - 0.5 and ln[4] + ln[5] > 0.5:
                e_ = min(x + ln[4], x2)
                poly.append(([(x - gx0, -h), (e_ - gx0, -h), (e_ - gx0, h), (x - gx0, h)], False))
                x += ln[4] + ln[5]
        if hk:
            w = max(1.0, hk[3]) / 2.0
            poly.append(([(hk[0] - w - gx0, hk[1] - y), (hk[0] + w - gx0, hk[1] - y), (hk[0] + w - gx0, hk[2] - y), (hk[0] - w - gx0, hk[2] - y)], False))
        out.append({"kind": {("8", 1): "8va", ("8", -1): "8vb", ("15", 1): "15ma", ("15", -1): "15mb"}[(num, way)], "start": ns[0], "stop": ns[-1], "x1": gx0, "x2": float(x2), "y": float(y),
                    "staff": (t[0], t[1]), "ink": sorted(poly, key=lambda v: v[1])})
    score.ottavas = out
    return len(out)


def sync_lines(score, vec, groups):
    """점점 세게(cresc. - - -)의 점선, 페달의 점선, 성부를 잇는 빗금 — 음악의 뜻은 글자가 지니고 있으므로 원본 도형 그대로 그린다"""
    from .glyph_symbols import _figure
    n = 0
    ot = [(o["x1"], o["x2"], o["y"]) for o in getattr(score, "ottavas", None) or []]
    for x0, x1, y, w, on, off in vec["dashed"]:
        if any(a - 5 < x0 and x1 < b + 5 and abs(v - y) < 5 for a, b, v in ot) or on + off < 1:
            continue
        poly, x, h = [], x0, max(1.0, w) / 2.0
        while x < x1 - 0.5:
            e = min(x + max(on, w), x1)
            poly.append([(x - x0, 0.0), (e - x0, 0.0), (e - x0, 2 * h), (x - x0, 2 * h)])
            x += on + off
        n += _figure(score, {"x0": x0, "x1": x1, "y0": y - h, "y1": y + h, "poly": poly}, groups)
    il = next(((g[0][4] - g[0][0]) / 4.0 for g in (groups or {}).values() if g), 20.0)
    gls = [(g["x1"], g["x2"], g["y1"], g["y2"]) for g in getattr(score, "glissandos", None) or []]
    hp = [q for g in vec["hairpins"] for q in ((g["x1"], g["x2"], min(g["top"] + g["bot"]), max(g["top"] + g["bot"])),)]
    for x0, y0, x1, y1, w, on, off in vec["lines"]:
        if abs(y1 - y0) < 0.12 * abs(x1 - x0) and any(a - 5 < x0 and x1 < b + 5 and c - 5 < min(y0, y1) and max(y0, y1) < d + 5 for a, b, c, d in hp):
            continue                                          # 쐐기의 한 변
        t, k = min(y0, y1), max(1.0, w) / 2.0
        L = float(np.hypot(x1 - x0, y1 - y0))
        if L < 2.6 * il or any(a - il < x0 and x1 < b + il and min(c, d) - il < t and max(y0, y1) < max(c, d) + il for a, b, c, d in gls):
            continue                                          # 꾸밈음의 빗금과 글리산도는 이미 그린다
        dx, dy = -(y1 - y0) / L * k, (x1 - x0) / L * k
        cut = [(0.0, 1.0)]
        if on + off > 1:                                      # 비스듬한 점선(두 손 사이를 옮겨 가는 선율)
            cut, s = [], 0.0
            while s < L - 0.5:
                cut.append((s / L, min(1.0, (s + max(on, w)) / L)))
                s += on + off
        at = lambda v, k_: (v * (x1 - x0) + k_ * dx, y0 - t + v * (y1 - y0) + k_ * dy)
        n += _figure(score, {"x0": x0, "x1": x1, "y0": t, "y1": max(y0, y1), "poly": [[at(a, 1), at(b, 1), at(b, -1), at(a, -1)] for a, b in cut]}, groups)
    return n


def _stroked(R, obj) -> bool:
    """칠하지 않고 선만 그은 도형인가"""
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    return bool(R.FPDFPath_GetDrawMode(obj, ctypes.byref(fill), ctypes.byref(stroke))) and fill.value == 0 and bool(stroke.value)


def bare_brackets(score, glyphs, staff_groups):
    """[v11.30] 숫자 없이 괄호만 찍은 잇단음표: 원본 괄호를 그 모양 그대로 얹는다(길이는 정확 판독이 따로 안다). 반환: 개수"""
    from .exact_reader import digits
    vec = getattr(score, "_vectors", None) or {}
    n = 0
    for pts, lw in vec.get("tupw") or []:
        x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
        cx, cy = (x0 + x1) / 2.0, (pts[1][1] + pts[2][1]) / 2.0
        near = [(min(abs(cy - (g[0] + g[4]) / 2.0) for g in grp), sid, grp) for sid, grp in (staff_groups or {}).items()]
        if not near:
            continue
        _d, sid, grp = min(near, key=lambda t: t[0])
        il = (grp[0][4] - grp[0][0]) / 4.0
        if any(x0 < d[1] < x1 and abs(d[2] - cy) < 2 * il for d in digits(glyphs or [], grp, il)):
            continue                                          # 숫자가 있으면 잇단음표가 제 괄호를 그린다
        ms = [m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)]
        if not ms:
            continue
        m = min(ms, key=lambda q: 0 if q._src_bounds[0] <= cx < q._src_bounds[1] else min(abs(q._src_bounds[0] - cx), abs(q._src_bounds[1] - cx)))
        if any(k.get("kind") == "figure" and abs(k["x"] - cx) < 3 and abs(k["y"] - cy) < 3 for k in getattr(m, "nav", None) or []):
            continue
        polys, h = [], max(lw, 1.0) / 2.0
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            dx, dy = bx - ax, by - ay
            ln = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            ux, uy = -dy / ln * h, dx / ln * h
            polys.append([(ax + ux - cx, ay + uy - cy), (bx + ux - cx, by + uy - cy), (bx - ux - cx, by - uy - cy), (ax - ux - cx, ay - uy - cy)])
        ys = [p[1] for p in pts]
        m.nav = list(getattr(m, "nav", None) or []) + [{"kind": "figure", "x": cx, "y": cy, "h": max(ys) - min(ys), "symbol_only": True, "poly": polys, "holes": []}]
        n += 1
    return n


def solid_dashed_bars(gray, pdf_path, page_index, dpi, x0, y0):
    """[v11.30] 인식기는 점선 마디선을 마디선으로 보지 않아 두 마디가 합쳐진다 → 인식용 그림에서만 이어 긋는다. 반환: (그림, 개수)"""
    try:
        v = read_page(pdf_path, page_index, dpi, x0, y0)["vdash"]
    except Exception:
        return gray, 0
    if not v:
        return gray, 0
    gray = gray.copy()
    for x, ya, yb, lw, _on, _off in v:
        w = max(lw, 2.0) / 2.0
        gray[int(max(0, ya)):int(yb) + 1, int(max(0, round(x - w))):int(round(x + w)) + 1] = 0
    return gray, len(v)


def bar_styles(score, staff_groups, staff_parts):
    """[v11.30] 원본의 마디선 모양: 점선 마디선, 그리고 파트가 달라도 이어 그은 마디선(header_x[줄][위 보표]["bar_join"])"""
    vec = getattr(score, "_vectors", None) or {}
    if not vec:
        return
    if getattr(score, "header_x", None) is None:
        score.header_x = {}
    for sid, grp in (staff_groups or {}).items():
        il = (grp[0][4] - grp[0][0]) / 4.0
        ms = [m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)]
        for m in ms:
            b = m._src_bounds[1]
            d = next((q for q in vec.get("vdash") or [] if abs(q[0] - b) < 1.0 * il and q[1] < grp[-1][4] and q[2] > grp[0][0]), None)
            if d and getattr(m, "end_barline", "normal") == "normal":
                m.end_barline, m.bar_dash = "dotted", (d[4], d[5], d[3])
        pp = (staff_parts or {}).get(sid) or []
        for a in range(len(grp) - 1):
            if len(pp) <= a + 1 or pp[a] == pp[a + 1]:
                continue
            g0, g1 = grp[a][4] + 0.3 * il, grp[a + 1][0] - 0.3 * il
            hit = [any(abs(q[0] - m._src_bounds[1]) < 1.0 * il and q[1] <= g0 and q[2] >= g1 for q in vec.get("vlines") or []) for m in ms]
            if hit and sum(hit) >= 0.7 * len(hit):
                score.header_x.setdefault(sid, {}).setdefault(a + 1, {})["bar_join"] = 1.0


def sync_lyric_lines(score, vec, groups):
    """[v11.20] 길게 끄는 음절의 밑줄: 가사가 달린 보표 아래에 따로 그은 가로선"""
    from .glyph_symbols import _figure
    n = 0
    sung = {(m.system, e.staff_no) for m in score.measures for e in m.elements if e.lyrics}
    for sid, grp in (groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            if (sid, sn) not in sung:
                continue
            il = (ys[4] - ys[0]) / 4.0
            nx = grp[sn][0] if sn < len(grp) else ys[4] + 9 * il
            for x0, x1, y, w in vec["hlines"]:
                if x1 - x0 < 1.0 * il or not ys[4] + 2.2 * il < y < min(nx - 1.0 * il, ys[4] + 9 * il):
                    continue
                near = [g for g in score._glyphs or [] if 0xE0A0 <= (g.get("code") or 0) <= 0xE0FF and x0 - 0.3 * il < (g["x0"] + g["x1"]) / 2.0 < x1 + 0.3 * il
                        and abs((g["y0"] + g["y1"]) / 2.0 - y) < 6 * il and x1 - x0 < 3.5 * il]
                if near:                                      # 덧줄
                    continue
                h = max(1.0, w) / 2.0
                n += _figure(score, {"x0": x0, "x1": x1, "y0": y - h, "y1": y + h, "poly": [[(0.0, 0.0), (x1 - x0, 0.0), (x1 - x0, 2 * h), (0.0, 2 * h)]]}, groups)
    return n


def run(score, groups):
    vec = getattr(score, "_vectors", None)
    if not vec or not any(vec.get(k) for k in ("slurs", "hairpins", "dashed", "lines", "hlines")):
        return 0
    return sync_slurs(score, vec, groups) + sync_hairpins(score, vec, groups) + sync_lines(score, vec, groups) + sync_lyric_lines(score, vec, groups)
