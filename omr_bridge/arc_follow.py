# omr_bridge/arc_follow.py
"""[v10.90] 이음줄·붙임줄이 원본 선을 끝까지 그대로 따라가게 한다.

예전에는 한 줄 안에서 끝나는 이음줄만 '따라간 점'(src_poly)을 지녔고, 줄·쪽을 넘어가는 반쪽(src_curve_a/b, half_arcs)은
따라간 점을 버리고 3차 곡선 하나로 줄여 그렸다. 여러 마디를 덮는 긴 구절 이음줄은 양 끝이 가파르고 가운데가 평평해
곡선 하나로는 0.3~1칸씩 떠 있었다(가곡 164곡에서 긴 곡선 약 1,000건)."""
import numpy as np


def _smooth(xs, ys, il):
    """0.35칸 간격의 점 목록(가운데값 → 가벼운 고르기)"""
    n = max(8, int((xs[-1] - xs[0]) / (0.35 * il)))
    gx = np.linspace(xs[0], xs[-1], n)
    gy = []
    for x in gx:
        q = np.abs(xs - x) <= 0.3 * il
        gy.append(float(np.median(ys[q])) if q.sum() >= 2 else float(np.interp(x, xs, ys)))
    gy = np.array(gy)
    gy[1:-1] = (gy[:-2] + 2 * gy[1:-1] + gy[2:]) / 4.0
    return [(float(a), float(b)) for a, b in zip(gx, gy)]


def _bezier(pts):
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    lo, hi = x[0], x[-1]
    m = [float(np.interp(lo + (hi - lo) * k / 3.0, x, y)) for k in range(4)]
    q1 = (-5 * m[0] + 18 * m[1] - 9 * m[2] + 2 * m[3]) / 6.0
    q2 = (2 * m[0] - 9 * m[1] + 18 * m[2] - 5 * m[3]) / 6.0
    d = (hi - lo) / 3.0
    return (float(lo), m[0], float(lo + d), q1, float(lo + 2 * d), q2, float(hi), m[3])


def _on(ink, px, py, tol):
    """곡선 점마다 tol 안에 가는 잉크가 있으면 그 가운데 높이, 없으면 NaN"""
    H, W = ink.shape
    out = np.full(len(px), np.nan)
    for i, (x, y) in enumerate(zip(px, py)):
        xi = int(round(x))
        a, b = int(max(0, y - tol)), int(min(H, y + tol + 1))
        if not 0 <= xi < W or a >= b:
            continue
        c = np.nonzero(ink[a:b, xi])[0]
        if not len(c):
            continue
        k = a + int(c[np.argmin(np.abs(c + a - y))])
        u = v = k
        while u > 0 and ink[u - 1, xi]:
            u -= 1
        while v < H - 1 and ink[v + 1, xi]:
            v += 1
        if v - u + 1 <= 0.42 * tol / 0.35:
            out[i] = (u + v) / 2.0
    return out


def _follow(ink, lines, px, py, il):
    """지금 곡선이 원본 선과 만나는 곳에서 시작해 양쪽으로 따라간다 → 점 목록 또는 None(이미 맞거나 믿을 수 없음)"""
    from .selfcheck import _trace
    fine = np.abs(_on(ink, px, py, 0.35 * il) - py) < 0.13 * il
    if fine.mean() > 0.9:
        return None
    y = _on(ink, px, py, 0.5 * il)
    ok = ~np.isnan(y)
    step = max(1e-6, (px[-1] - px[0]) / max(1, len(px) - 1))
    need, best = max(4, int(0.8 * il / step)), None
    runs, i = [], 0
    while i < len(px):                                       # 선이 고르게 이어지는 토막
        j = i
        while j < len(px) and ok[j] and (j == i or abs(y[j] - y[j - 1]) < 0.12 * il):
            j += 1
        if j - i >= need:
            runs.append((i, j))
        i = max(j, i + 1)
    L = px[-1] - px[0]
    for i, j in sorted(runs, key=lambda r: r[0] - r[1])[:4]:
        near = np.mean([min(abs(v - l) for l in lines) < 0.14 * il for v in y[i:j]])
        if near > 0.5 or np.ptp(y[i:j]) < 0.02 * il and near > 0.2:
            continue                                         # 오선 줄 토막
        seed = np.zeros(ink.shape, bool)
        seed[np.round(y[i:j]).astype(int), np.clip(np.round(px[i:j]).astype(int), 0, ink.shape[1] - 1)] = True
        t = _trace(ink, lines, seed, il)
        if t is None:
            continue
        tx, ty = np.asarray(t[0], float), np.asarray(t[1], float)
        if len(tx) < 8:
            continue
        cover = min(tx[-1], px[-1]) - max(tx[0], px[0])
        if best is None or cover > best[0]:
            best = (cover, tx, ty)
    if best is None or best[0] < 0.75 * L or best[1][0] < px[0] - 3 * il or best[1][-1] > px[-1] + 3 * il:
        return None
    _c, tx, ty = best
    u = np.linspace(-1, 1, len(tx))
    if np.abs(np.polyval(np.polyfit((tx - tx.mean()) / (np.ptp(tx) / 2.0), ty, 6 if L > 12 * il else 4), (tx - tx.mean()) / (np.ptp(tx) / 2.0)) - ty).max() > 0.5 * il:
        return None                                          # 매끈한 활이 아니다(다른 획으로 옮겨 탐)
    chord = ty[0] + (ty[-1] - ty[0]) * (u + 1) / 2.0
    d = ty - np.interp(tx, [tx[0], tx[-1]], [ty[0], ty[-1]])
    if min(d.max(), -d.min()) > 0.3 * max(d.max(), -d.min()) + 0.15 * il or len(chord) == 0:
        return None                                          # S자
    vx = np.linspace(max(px[0], tx[0]), min(px[-1], tx[-1]), 40)
    if np.median(np.abs(np.interp(vx, tx, ty) - np.interp(vx, px, py))) > 1.0 * il:
        return None                                          # 겹쳐 있는 다른 선
    return _smooth(tx, ty, il)


def run(score, gray, staff_groups):
    """반환: 고친 선의 수"""
    from .source_extras import _no_staff
    from .selfcheck import _curve_pts
    H, W = gray.shape[:2]
    sysof = {id(e): m.system for m in score.measures for e in m.elements}
    clean, n = {}, 0

    def job(host, c, poly):
        sid, sn = sysof.get(id(host)), getattr(host, "staff_no", 1) or 1
        grp = (staff_groups or {}).get(sid) or []
        if c is None or sn > len(grp):
            return None
        ys = grp[sn - 1]
        il = (ys[4] - ys[0]) / 4.0
        if c[6] - c[0] < 2.5 * il:
            return None
        if (sid, sn) not in clean:
            y0, y1 = int(max(0, ys[0] - 10 * il)), int(min(H, ys[4] + 10 * il))
            ink = _no_staff((gray[y0:y1] < 140).astype(np.uint8), ys, y0, il)
            for g in grp:                                    # 옆 보표의 오선도 걷는다(두 보표 사이의 긴 이음줄)
                if g is not ys:
                    ink = _no_staff(ink, g, y0, il)
            clean[(sid, sn)] = (y0, ink > 0, [l - y0 for g in grp for l in g])
        y0, ink, lines = clean[(sid, sn)]
        if poly:
            px, py = np.array([p[0] for p in poly], float), np.array([p[1] for p in poly], float)
        else:
            px, py = _curve_pts(c)
            px, py = np.asarray(px, float), np.asarray(py, float)
        gx = np.linspace(px[0], px[-1], max(30, int((px[-1] - px[0]) / (0.12 * il))))
        q = _follow(ink, lines, gx, np.interp(gx, px, py) - y0, il)
        return [(x, y + y0) for x, y in q] if q else None
    for a in score.arcs:
        for k, host in (("", a.start), ("_a", a.start), ("_b", a.stop)):
            c, sid = getattr(a, "src_curve" + k, None), sysof.get(id(host))
            if not k and c is not None and sid in (staff_groups or {}):
                g = staff_groups[sid][0]
                if c[6] - c[0] < 6.0 * (g[4] - g[0]) / 4.0:
                    continue                                 # 한 줄 안의 짧은 이음줄은 앞 단계(refit_arcs)가 더 정확하다 — 머리 윤곽을 따라가지 않게
            q = job(host, c, getattr(a, "src_poly" + k, None))
            if q:
                setattr(a, "src_curve" + k, _bezier(q))
                setattr(a, "src_poly" + k, q)
                n += 1
    for m in score.measures:
        for e in m.elements:
            hs = getattr(e, "half_arcs", None)
            if hs:
                new = []
                for h in hs:
                    q = job(e, h["curve"], h.get("poly"))
                    new.append(dict(h, curve=_bezier(q), poly=q) if q else h)
                    n += bool(q)
                e.half_arcs = new
    return n


def drop_accents_on_arcs(score, gray, staff_groups):
    """이음줄이 오선·머리와 만나는 토막을 악센트(>)로 읽은 것을 지운다(An die Tauben 25~33마디): 그 자리의 잉크가 모두 이음줄일 때만.
    반환: 마디 번호들."""
    out = set()
    H, W = gray.shape[:2]
    lines = []
    for a in score.arcs:
        for k in ("src_poly", "src_poly_a", "src_poly_b"):
            q = getattr(a, k, None)
            if q and len(q) >= 3:
                lines.append((np.array([p[0] for p in q], float), np.array([p[1] for p in q], float)))
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            arts = getattr(e, "articulations", None)
            if not arts or not e.src_bbox or e.staff_no > len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            keep = []
            for q in arts:
                if q.get("kind") != "accent" or q.get("dx") is None or q.get("dy") is None:
                    keep.append(q)
                    continue
                x, y = e.src_bbox[0] + e.src_bbox[2] / 2.0 + q["dx"], e.src_bbox[1] + e.src_bbox[3] / 2.0 + q["dy"]
                near = [(xs, v) for xs, v in lines if xs[0] < x < xs[-1] and abs(float(np.interp(x, xs, v)) - y) < 0.6 * il]
                if not near:
                    keep.append(q)
                    continue
                x0, x1, y0, y1 = int(max(0, x - 0.8 * il)), int(min(W, x + 0.8 * il)), int(max(0, y - 0.6 * il)), int(min(H, y + 0.6 * il))
                ink = gray[y0:y1, x0:x1] < 140
                gy, gx = np.mgrid[y0:y1, x0:x1]
                for xs, v in near:
                    ink &= np.abs(gy - np.interp(gx, xs, v)) > 0.2 * il
                for l in ys:
                    ink &= np.abs(gy - l) > 0.12 * il
                if ink.sum() < 0.12 * il * il:
                    out.add(m.number)
                else:
                    keep.append(q)
            if len(keep) != len(arts):
                e.articulations = keep
    return sorted(out)
