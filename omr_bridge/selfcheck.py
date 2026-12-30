"""[v9.98] 자기 점검 — 다 만든 편집 악보를 원본과 겹쳐 보고(verify.diff_page), 남은 선을 원본에서 따라가 이음줄·붙임줄을 바로잡는다.

고친 뒤 다시 겹쳐 보아 차이가 실제로 줄었을 때만 받아들이고, 아니면 되돌린다. 차이가 없는 쪽은 한 번 겹쳐 보는 것으로 끝난다."""
import cv2
import numpy as np

_CURVES = ("src_curve", "src_curve_a", "src_curve_b", "src_poly", "src_poly_a", "src_poly_b", "src_above", "above", "no_half_a", "no_half_b")


class _Page:
    """이 쪽을 원본 크기로 그려 겹쳐 보는 도구."""

    def __init__(self, pm, bgr):
        from omr_bridge import verify as vf
        self.pm, self.vf, self.gray = pm, vf, vf._gray(bgr)

    def look(self, sid=None):
        """sid를 주면 그 줄(시스템)의 띠만 비교한다 — 한 마디를 고쳐 볼 때마다 쪽 전체를 견주던 것이 시간의 절반이었다."""
        from score import layout as sl, render as sr
        pm, vf = self.pm, self.vf
        lay = sl.layout_score_world(pm.score, staves_by_system=pm.by_sys, sx=pm.sx, sy=pm.sy, barlines=pm.barlines,
                                    staff_groups=pm.staff_groups, staff_left_by_line=pm.staff_left, staff_clefs=pm.staff_clefs,
                                    staff_parts=pm.staff_parts)
        lay.header_items = pm.header_items
        lay.no_measure_numbers = True
        h, w = self.gray.shape[:2]
        img, lm = sr.render(lay, w, h, F=1, return_margin=True)
        ren = np.array(img.convert("L").crop((lm, 0, lm + w, h)))
        il = vf._il_of(pm.staff_groups, pm.sy)
        pd = vf.PageData(1, self.gray, ren, vf._staves_from_groups(pm.staff_groups, pm.sy), il,
                         [(b.measure.number, b.measure.system, b.bbox[0], b.bbox[2]) for b in lay.measure_boxes],
                         vf._harmony_boxes(pm.score, il, pm.sx, pm.sy, 0.0, h, pm.header_items))
        if sid is not None:
            ya, yb = self._band(sid, h)
            pd = vf.PageData(1, self.gray[ya:yb], ren[ya:yb], [(l_, t_ - ya, b_ - ya) for l_, t_, b_ in pd.staves if l_ == sid], il,
                             [q for q in pd.boxes if q[1] == sid],
                             [(tb[0], tb[1] - ya, tb[2], tb[3] - ya) + tuple(tb[4:]) for tb in pd.text_boxes if tb[3] > ya and tb[1] < yb])
            res = vf.diff_page(pd)
            for q in res["blobs"]:
                q["y"] += ya
            return res["blobs"], None, il
        self.pd = pd
        res = vf.diff_page(pd)
        return res["blobs"], res["_masks"], il


    def _band(self, sid, h):
        g, sy = self.pm.staff_groups, self.pm.sy
        top, bot = g[sid][0][0] * sy, g[sid][-1][4] * sy
        il = (g[sid][0][4] - g[sid][0][0]) * sy / 4.0
        up = max((v[-1][4] * sy for k, v in g.items() if v and v[-1][4] * sy < top), default=0.0)
        dn = min((v[0][0] * sy for k, v in g.items() if v and v[0][0] * sy > bot), default=float(h))
        # 옆 줄과의 사이까지만(옆 줄의 오선은 넣지 않는다)
        return int(max(0, up + il if up else 0, top - 14 * il)), int(min(h, dn - il if dn < h else h, bot + 14 * il))


def _weight(blobs):
    return sum(b["miss"] + b["extra"] for b in blobs)


def _trace(ink, lines, seed, il):
    """씨앗 픽셀(따라갈 선의 일부)에서 양쪽으로 선을 따라간다. ink는 오선을 뺀 원본. 반환 (xs, ys) 또는 None."""
    H, W = ink.shape
    sy, sx = np.nonzero(seed)
    if len(sx) < 6:
        return None

    def run(x, y):
        i, r = int(round(y)), max(2, int(round(0.32 * il)))
        a, b = max(0, i - r), min(H, i + r + 1)
        if a >= b or not 0 <= x < W:
            return None
        q = np.nonzero(ink[a:b, x])[0]
        if not len(q):
            return None
        k = a + int(q[np.argmin(np.abs(q + a - y))])
        u = v = k
        while u > 0 and ink[u - 1, x]:
            u -= 1
        while v < H - 1 and ink[v + 1, x]:
            v += 1
        return (u + v) / 2.0, v - u + 1

    def wide(x, step, y):
        """굵은 토막이 0.45칸 넘게 이어지면 음표 머리·빔이다(이음줄의 가파른 끝은 금세 끝난다)"""
        k = 0
        for d in range(int(0.7 * il)):
            q = run(x + step * d, y)
            k += q is not None and q[1] > 0.42 * il
        return k > 0.45 * il
    px, py = [], []
    for x in range(int(sx.min()), int(sx.max()) + 1):
        c = sy[sx == x]
        if not len(c):
            continue
        r = run(x, float(np.median(c)))
        if r and r[1] <= 0.42 * il:
            px.append(float(x))
            py.append(r[0])
    if len(px) < max(5, 0.35 * il):
        return None
    for step in (1, -1):
        gap = thick = steep = 0
        x = int(px[-1] if step > 0 else px[0])
        while 0 < x + step < W - 1:
            x += step
            n = int(min(len(px), 3.0 * il))
            qx, qy = (px[-n:], py[-n:]) if step > 0 else (px[:n], py[:n])
            ref = qx[-1] if step > 0 else qx[0]
            c = np.polyfit(np.array(qx) - ref, qy, 2 if n > 1.2 * il else 1)
            y = float(np.polyval(c, x - ref))
            if not 0 <= y < H:
                break
            r = run(x, y)
            near_line = any(abs(y - l) < 0.3 * il for l in lines)      # 오선과 겹친 곳은 지워져 있다
            if r is None:
                gap += 1
                if gap > (1.4 * il if near_line else 0.3 * il):
                    break
                continue
            if r[1] > 0.42 * il and r[1] <= 1.3 * il and n >= 4 and steep < 0.4 * il and not thick \
                    and px[-1] - px[0] > 5.0 * il and not wide(x, step, r[0]) \
                    and abs(qy[-1 if step > 0 else 0] - qy[-4 if step > 0 else 3]) > 1.5:
                # [v10.90] 가파르게 떨어지는 끝: 한 세로칸에 선이 길게 걸린다. 가던 쪽으로 이어질 때만(기둥은 훨씬 길고 머리는 넓다)
                last = qy[-1] if step > 0 else qy[0]
                way = np.sign(last - (qy[-4] if step > 0 else qy[3]))
                if way * (r[0] - last) > 0 and abs(r[0] - last) <= 0.5 * r[1] + 0.3 * il:
                    steep += 1
                    gap = 0
                    if step > 0:
                        px.append(float(x))
                        py.append(r[0])
                    else:
                        px.insert(0, float(x))
                        py.insert(0, r[0])
                    continue
            if r[1] > 0.42 * il:                               # 기둥·빔·머리를 지나는 곳
                thick += 1
                if thick > (1.6 if px[-1] - px[0] > 5.0 * il else 1.0) * il:                           # [v10.90] 음표 머리(폭 1.25칸) 뒤를 지나는 이음줄도 따라간다
                    break
                continue
            if gap + thick and abs(r[0] - y) > 0.25 * il:
                gap += 1
                if gap > 1.4 * il:
                    break
                continue
            gap = thick = 0
            if step > 0:
                px.append(float(x))
                py.append(r[0])
            else:
                px.insert(0, float(x))
                py.insert(0, r[0])
    return _cut_cusps(np.array(px), np.array(py), float(np.median(sx)), il)


def _cut_cusps(px, py, x0, il):
    """[v10.90] 한 음에서 끝나는 이음줄과 거기서 시작하는 이음줄은 뾰족하게 만난다. 이어 따라갔으면 그 꼭짓점에서 잘라 씨앗이 있는 쪽만 남긴다
    (하얀 겨울 37마디). 활은 처음부터 끝까지 한쪽으로만 휘므로, 거꾸로 급히 꺾이는 곳이 만나는 자리다."""
    if len(px) < 20 or px[-1] - px[0] < 4 * il:
        return px, py
    d = []
    for x in np.arange(px[0] + 0.9 * il, px[-1] - 0.9 * il, max(1.0, 0.1 * il)):
        a, b = (px > x - 0.9 * il) & (px < x - 0.1 * il), (px > x + 0.1 * il) & (px < x + 0.9 * il)
        if a.sum() >= 5 and b.sum() >= 5:
            d.append((x, np.polyfit(px[b], py[b], 1)[0] - np.polyfit(px[a], py[a], 1)[0]))
    if len(d) < 6:
        return px, py
    sign = np.sign(np.median([v for _x, v in d]))
    cuts = sorted((v * sign, x) for x, v in d if v * sign < -0.35)
    for _v, x in cuts:
        if px[0] < x < px[-1]:
            k = px < x if x0 < x else px > x
            if k.sum() >= 8:
                px, py = px[k], py[k]
    return px, py


def _shape(px, py, il):
    """따라간 점들이 활 모양이면 (네 점 곡선, 점 목록, 위로 볼록한가), 아니면 None."""
    L = px[-1] - px[0]
    if L < 1.1 * il:
        return None
    mid, sc = (px[0] + px[-1]) / 2.0, L / 2.0
    p = np.polyfit((px - mid) / sc, py, 6 if L > 20 * il else 4 if L > 6 * il else 3 if L > 2 * il else 2)
    f = lambda x: float(np.polyval(p, (x - mid) / sc))
    if np.mean(np.abs(np.polyval(p, (px - mid) / sc) - py)) > (0.25 if L > 20 * il else 0.12) * il:
        return None
    if np.mean(np.abs(np.polyval(p, (px - mid) / sc) - py) > 0.45 * il) > 0.02:
        return None                                          # [v10.90] 도중에 다른 획으로 옮겨 탔다 돌아온 것(뾰족한 혹)
    lo, hi = float(px[0]), float(px[-1])
    bulge = f(mid) - (f(lo) + f(hi)) / 2.0
    if abs(bulge) < max(0.10 * il, min(0.02 * L, 0.6 * il)) or abs(bulge) > 0.6 * L:
        return None
    ym = [f(lo), f(lo + L / 3.0), f(lo + 2 * L / 3.0), f(hi)]
    q1, q2 = (-5 * ym[0] + 18 * ym[1] - 9 * ym[2] + 2 * ym[3]) / 6.0, (2 * ym[0] - 9 * ym[1] + 18 * ym[2] - 5 * ym[3]) / 6.0
    curve = (lo, ym[0], lo + L / 3.0, q1, lo + 2 * L / 3.0, q2, hi, ym[3])
    pts = []
    for x in np.linspace(lo, hi, max(8, int(L / (0.35 * il)))):
        q = np.abs(px - x) <= 0.3 * il
        pts.append((float(x), float(np.median(py[q])) if q.sum() >= 2 and lo < x < hi else float(py[0] if x <= lo else py[-1]) if abs(f(x) - (py[0] if x <= lo else py[-1])) < 0.8 * il else f(x)))
    yy = np.array([v for _x, v in pts])
    yy[1:-1] = (yy[:-2] + 2 * yy[1:-1] + yy[2:]) / 4.0
    return curve, [(x, float(v)) for (x, _v), v in zip(pts, yy)], bulge < 0


def _curve_pts(c, n=40):
    t = np.linspace(0, 1, n)
    b = ((1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3)
    return sum(k * c[2 * i] for i, k in enumerate(b)), sum(k * c[2 * i + 1] for i, k in enumerate(b))


def _snap(score):
    return (list(score.arcs), [(a, {k: getattr(a, k) for k in _CURVES + ("kind", "start", "stop") if hasattr(a, k)}) for a in score.arcs],
            [(e, getattr(e, "half_arcs", None)) for m in score.measures for e in m.elements])


def _restore(score, snap):
    arcs, st, half = snap
    score.arcs[:] = arcs
    for e, v in half:
        if v is not None:
            e.half_arcs = v
        elif "half_arcs" in vars(e):
            del e.half_arcs
    for a, d in st:
        for k in _CURVES:
            if k in d:
                setattr(a, k, d[k])
            elif k in vars(a):
                delattr(a, k)


def _apply(score, sid, sn, il, shp, sx, sy, new_only=False, ink=None):
    """활 모양 하나를 알맞은 이음줄에 입히거나 새로 넣는다. 바꿨으면 마디 번호, 아니면 None. 모든 좌표는 악보 좌표로 바꿔 쓴다."""
    from score.model import Arc
    c, pts, above = shp
    c = tuple(v / (sx if i % 2 == 0 else sy) for i, v in enumerate(c))
    pts = [(x / sx, y / sy) for x, y in pts]
    il = il / sy
    x0, x1, ym = c[0], c[6], pts[len(pts) // 2][1]
    where = {id(e): m for m in score.measures for e in m.elements}
    heads = [(m, e, e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0) for m in score.measures
             if m.system == sid for e in m.elements if e.kind == "note" and e.src_bbox and e.staff_no == sn]
    cand = []
    for a in score.arcs:
        ms, me = where.get(id(a.start)), where.get(id(a.stop))
        if ms is None or me is None:
            continue
        ks = [("src_curve", a.start, a.stop)] if ms.system == me.system else [("src_curve_a", a.start, None), ("src_curve_b", None, a.stop)]
        for k, s, t in ks:
            host = s or t
            if (ms if s is not None else me).system != sid or host.staff_no != sn or not host.src_bbox:
                continue
            old = getattr(a, k, None)
            sxx = s.src_bbox[0] + s.src_bbox[2] / 2.0 if s is not None and s.src_bbox else None
            txx = t.src_bbox[0] + t.src_bbox[2] / 2.0 if t is not None and t.src_bbox else None
            d = 0.0
            for note_x, cur, new in ((sxx, old[0] if old else None, x0), (txx, old[6] if old else None, x1)):
                if note_x is None:
                    continue
                d += min(abs(note_x - new), abs(cur - new) if cur is not None else 1e9)
            if d > 2.6 * il:
                continue
            ys = [q.src_bbox[1] + q.src_bbox[3] / 2.0 for q in (s, t) if q is not None and q.src_bbox]
            hy = abs(ym - sum(ys) / len(ys))
            twin = old is not None and any(o is not a and getattr(o, "src_curve", None) is not None and k == "src_curve"
                                           and max(abs(u - v) for u, v in zip(o.src_curve, old)) < 0.35 * il for o in score.arcs)
            far = 0.0
            if old is not None:
                _ox, oy = _curve_pts(old)
                far = abs(float(oy[len(oy) // 2]) - ym)
                # [v10.02] 그 이음줄이 이미 제 잉크 위에 놓여 있고 새 선과 떨어져 있으면 둘은 서로 다른 겹친 선이다(Let It Be 15마디)
                if ink is not None and not twin and _ox[0] < x1 and _ox[-1] > x0:
                    vx = np.linspace(max(_ox[0], x0), min(_ox[-1], x1), 25)
                    vo, vn = np.interp(vx, _ox, oy), np.interp(vx, [q[0] for q in pts], [q[1] for q in pts])
                    px_, py_ = np.clip((_ox * sx).astype(int), 0, ink.shape[1] - 1), np.clip((oy * sy).astype(int), 1, ink.shape[0] - 2)
                    on = np.mean(ink[py_, px_] | ink[py_ - 1, px_] | ink[py_ + 1, px_]) > 0.9
                    # [v10.50] 이미 제 잉크 위에 있는 선을 두 머리의 바깥까지 늘이지 않는다: 머리 윤곽을 선으로 따라간 것이다(가시 9마디).
                    # 여럿을 한꺼번에 고쳐 볼 때는 다른 선이 나아진 덕에 이런 선이 묻어 통과한다
                    if on and k == "src_curve" and s.src_bbox and t.src_bbox and x0 < s.src_bbox[0] and x1 > t.src_bbox[0] + t.src_bbox[2]:
                        continue
                    if np.median(np.abs(vo - vn)) > 0.28 * il and np.mean(ink[py_, px_] | ink[py_ - 1, px_] | ink[py_ + 1, px_]) > 0.9:
                        continue
            cand.append((d + 0.3 * hy + (0.0 if old is None or twin else 0.7 * max(0.0, far - 0.5 * il)), a, k, far, twin, old is None))
    if cand and not new_only:
        _v, a, k, far, twin, none = min(cand, key=lambda t: t[0])
        if none or twin or far < 1.3 * il or (above == getattr(a, "src_above", above) and far < 3.5 * il):
            setattr(a, k, c)
            setattr(a, k.replace("curve", "poly"), pts)      # [v10.90] 줄을 넘는 반쪽도 따라간 점을 그대로 지닌다
            a.src_above = a.above = above
            return (where.get(id(a.start)) or where.get(id(a.stop))).number
    # 새 이음줄: 양 끝 바로 옆 음(화음이면 선에 가까운 머리)
    ya, yb = pts[0][1], pts[-1][1]

    def pick(x, y):
        q = [t for t in heads if abs(t[2] - x) < 2.0 * il and abs(t[3] - y) < 4.8 * il]
        if not q and x1 - x0 > 7 * il:                       # [v10.02] 여러 음을 덮는 긴 구절 이음줄은 음에서 멀리 떠 있다(내 맘의 강물 4마디)
            q = [t for t in heads if abs(t[2] - x) < 2.4 * il and abs(t[3] - y) < (8.0 if x1 - x0 < 8 * il else 13.0) * il]
        return min(q, key=lambda t: abs(t[2] - x) + 0.6 * abs(t[3] - y)) if q else None
    s, t = pick(x0, ya), pick(x1, yb)
    if (s is None) != (t is None) and x1 - x0 > 5 * il:      # [v10.90] 한쪽 끝이 옆 보표의 음인 이음줄(두 손이 나눠 치는 음형)
        x, y = (x0, ya) if s is None else (x1, yb)
        q = [(m, e, e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0) for m in score.measures if m.system == sid
             for e in m.elements if e.kind == "note" and e.src_bbox and abs(e.staff_no - sn) == 1]
        q = [h for h in q if abs(h[2] - x) < 1.6 * il and abs(h[3] - y) < 5.0 * il]
        if q:
            h = min(q, key=lambda h: abs(h[2] - x) + 0.4 * abs(h[3] - y))
            s, t = (h, t) if s is None else (s, h)
    if s is not None and t is not None and s[1] is t[1]:     # 짧은 반쪽: 두 끝이 한 음을 가리키면 가까운 끝만(Let It Be 2마디)
        s, t = (s, None) if abs(s[2] - x0) < abs(t[2] - x1) else (None, t)
    if (s is None) != (t is None):
        return _half(score, sid, sn, il, c, above, s, t, heads, pts)
    if s is None or t is None or s[1] is t[1] or t[2] - s[2] < 0.6 * il:
        return None
    if any(a.start is s[1] and a.stop is t[1] for a in score.arcs):
        return None
    if s[1].step == t[1].step and s[1].octave == t[1].octave:
        nxt = [h for h in heads if s[2] + 0.6 * il < h[2] < t[2] - 0.6 * il and h[1].voice_no == s[1].voice_no]
        kind = "slur" if nxt else "tie"
    else:
        kind = "slur"
    for o in list(score.arcs):                              # 새 선의 토막을 따로 읽어 둔 것은 새 선 하나로 바꾼다(진도아리랑 4마디)
        v = getattr(o, "src_curve", None)
        if v is None or v[0] < x0 - 0.5 * il or v[6] > x1 + 0.5 * il or getattr(o, "kind", "") != "slur":
            continue
        ox, oy = _curve_pts(v)
        if np.mean(np.abs(np.interp(ox, [q[0] for q in pts], [q[1] for q in pts]) - oy)) < 0.45 * il:
            score.arcs.remove(o)
    a = Arc(start=s[1], stop=t[1], kind=kind, above=above)
    a.src_curve, a.src_poly, a.src_above, a.auto_added = c, pts, above, True
    score.arcs.append(a)
    return s[0].number


def _half(score, sid, sn, il, c, above, s, t, heads, pts=None):
    """[v10.02] 한쪽 끝에만 음이 있는 선 — 줄 머리·줄 끝, 도돌이·겹세로줄 앞뒤에서 끊긴 반쪽(내 맘의 강물 4·5마디, Let It Be 2마디).
    그 음에 half_arcs로 적어 두고, 앞줄 끝 반쪽과 다음 줄 머리 반쪽이 짝이 되면 pair_halves가 한 이음줄로 묶는다."""
    ms = sorted((m for m in score.measures if m.system == sid), key=lambda m: m.number)
    xs = {m.number: sorted(h[2] for h in heads if h[0] is m) for m in ms}
    for k, m in enumerate(ms):
        b = getattr(m, "_src_bounds", None)
        if not b or not xs[m.number]:
            continue
        if s is None:                                       # 왼쪽 끝: 줄 첫 마디나 도돌이·겹세로줄 다음 마디의 첫 음 앞
            if (k == 0 or ms[k - 1].end_barline != "normal" or getattr(m, "start_repeat", False)) \
                    and (k == 0 or b[0] - 0.8 * il <= c[0]) and c[0] < xs[m.number][0] - 0.4 * il and t[2] >= xs[m.number][0] - 0.1 * il:
                break
        elif (k == len(ms) - 1 or m.end_barline != "normal") and (k == len(ms) - 1 or c[6] <= b[1] + 0.8 * il) \
                and c[6] > xs[m.number][-1] + 0.4 * il and s[2] <= xs[m.number][-1] + 0.1 * il:
            break
    else:
        return None
    n = s or t
    old = list(getattr(n[1], "half_arcs", None) or [])
    if any(abs(q["curve"][0] - c[0]) < 0.6 * il and abs(q["curve"][6] - c[6]) < 0.6 * il and abs(q["curve"][3] - c[3]) < 0.5 * il for q in old):
        return None
    n[1].half_arcs = old + [{"curve": c, "poly": pts, "above": above, "side": "out" if t is None else "in"}]
    return n[0].number


def pair_halves(score):
    """앞줄 끝의 나가는 반쪽과 다음 줄 머리의 들어오는 반쪽(같은 보표, 같은 쪽으로 굽음)이 하나씩이면 두 줄에 걸친 한 이음줄로. 반환: 묶은 수."""
    from score.model import Arc
    ms = sorted(score.measures, key=lambda m: m.number)
    outs, ins, n = {}, {}, 0
    for m in ms:
        for e in m.elements:
            for h in getattr(e, "half_arcs", None) or []:
                last = all(q.system != m.system or q.number <= m.number for q in ms)
                first = all(q.system != m.system or q.number >= m.number for q in ms)
                if h["side"] == "out" and (last or not any(q.end_barline != "normal" and q.system == m.system and q.number >= m.number for q in ms)):
                    outs.setdefault((m.system, e.staff_no, h["above"]), []).append((e, h))
                elif h["side"] == "in" and (first or not any(q.end_barline != "normal" and q.system == m.system and q.number < m.number for q in ms)):
                    ins.setdefault((m.system - 1, e.staff_no, h["above"]), []).append((e, h))
    for k, o in outs.items():
        i = ins.get(k) or []
        if len(o) != 1 or len(i) != 1:
            continue
        (a, ha), (b, hb) = o[0], i[0]
        if any(x.start is a and x.stop is b for x in score.arcs):
            continue
        arc = Arc(start=a, stop=b, kind="slur", above=k[2])
        arc.src_curve_a, arc.src_curve_b, arc.src_above, arc.auto_added = ha["curve"], hb["curve"], k[2], True
        arc.src_poly_a, arc.src_poly_b = ha.get("poly"), hb.get("poly")
        score.arcs.append(arc)
        for e, h in ((a, ha), (b, hb)):
            e.half_arcs = [q for q in e.half_arcs if q is not h] or None
        n += 1
    return n


def fix_arcs(pm, bgr, rounds=2):
    """남은 차이가 이음줄·붙임줄이면 원본 선대로 고친다. 반환 (고친 마디들, 마지막 차이 덩어리들)."""
    from omr_bridge.source_extras import _no_staff
    score, page = pm.score, _Page(pm, bgr)
    blobs, masks, il = page.look()
    done = []
    staff_px = [(sid, k + 1, [y * pm.sy for y in ys]) for sid, g in (pm.staff_groups or {}).items() for k, ys in enumerate(g)]
    for _r in range(rounds):
        thin = [b for b in blobs if b["type"] in ("hline", "big", "head", "dot", "moved", "symbol") and b["staff_dist"] < 7]
        if not thin or not staff_px:
            break
        a, _b, miss, extra, _t = masks
        jobs, used = [], []
        for b in sorted(thin, key=lambda q: -q["miss"]):
            m = int(0.3 * il)
            X0, Y0, X1, Y1 = max(0, b["x"] - m), max(0, b["y"] - m), b["x"] + b["w"] + m, b["y"] + b["h"] + m
            cy = b["y"] + b["h"] / 2.0
            sid, sn, ys = min(staff_px, key=lambda s: max(s[2][0] - cy, cy - s[2][4], 0.0))
            ya, yb = int(max(0, ys[0] - 7 * il)), int(min(a.shape[0], ys[4] + 7 * il))
            clean = _no_staff(a[ya:yb].astype(np.uint8), ys, ya, il)
            for s_, _k, z in staff_px:                       # [v10.90] 두 보표 사이의 긴 이음줄이 옆 보표의 오선에서 끊기지 않게
                if s_ == sid and z is not ys:
                    clean = _no_staff(clean, z, ya, il)
            clean = clean > 0
            sub = (miss[Y0:Y1, X0:X1]).astype(np.uint8)
            n, lab, st, _c = cv2.connectedComponentsWithStats(sub, connectivity=8)
            for j in sorted(range(1, n), key=lambda j: -st[j][2])[:3]:
                if st[j][2] < 0.35 * il or st[j][4] > 0.45 * il * max(st[j][2], st[j][3]):
                    continue
                seed = np.zeros(clean.shape, bool)
                q = lab == j
                r0 = Y0 - ya
                y_, x_ = np.nonzero(q)
                keep = (y_ + r0 >= 0) & (y_ + r0 < clean.shape[0])
                seed[y_[keep] + r0, x_[keep] + X0] = True
                tr = _trace(clean, [v - ya for v in ys], seed & clean, il)
                if tr is None:
                    continue
                px, py = tr[0], tr[1] + ya
                if any(abs(px[0] - u[0]) < il and abs(px[-1] - u[1]) < il and abs(py.mean() - u[2]) < 0.5 * il for u in used):
                    continue
                shp = _shape(px, py, il)
                if shp is None:
                    continue
                used.append((px[0], px[-1], py.mean()))
                jobs.append((sid, sn, shp))
        # 원본보다 길게(또는 다르게) 그린 이음줄 — 그 곡선 밑의 원본 선을 다시 따라간다
        for b in blobs:
            if b["extra"] <= 2 * b["miss"]:
                continue
            for q in score.arcs:
                v = getattr(q, "src_curve", None)
                if v is None:
                    continue
                cx, cy_ = _curve_pts(tuple(z * (pm.sx if i % 2 == 0 else pm.sy) for i, z in enumerate(v)), 80)
                if not np.any((cx > b["x"] - 3) & (cx < b["x"] + b["w"] + 3) & (cy_ > b["y"] - 3) & (cy_ < b["y"] + b["h"] + 3)):
                    continue
                cm = float(cy_.mean())
                sid, sn, ys = min(staff_px, key=lambda s: max(s[2][0] - cm, cm - s[2][4], 0.0))
                ya, yb = int(max(0, ys[0] - 7 * il)), int(min(a.shape[0], ys[4] + 7 * il))
                clean = _no_staff(a[ya:yb].astype(np.uint8), ys, ya, il) > 0
                seed = np.zeros(clean.shape, np.uint8)
                cv2.polylines(seed, [np.stack([cx, cy_ - ya], 1).round().astype(np.int32)], False, 1, max(3, int(0.2 * il)))
                lo, hi = cx[0] + 0.25 * (cx[-1] - cx[0]), cx[0] + 0.75 * (cx[-1] - cx[0])
                seed[:, :int(lo)] = 0
                seed[:, int(hi):] = 0
                tr = _trace(clean, [v_ - ya for v_ in ys], (seed > 0) & clean, il)
                shp = _shape(tr[0], tr[1] + ya, il) if tr else None
                if shp:
                    jobs.append((sid, sn, shp))
        # 원본에 선이 없는데 그린 이음줄(곡선을 잰 적이 없는 것) — 잉크가 거의 없으면 지운다
        ghosts = []
        if any(b["extra"] > 2 * b["miss"] and b["type"] in ("hline", "head", "dot", "symbol", "big") for b in blobs):
            ghosts = [q for q in score.arcs if getattr(q, "src_curve", None) is None and getattr(q, "src_poly", None) is None
                      and getattr(q, "src_curve_a", None) is None and getattr(q, "src_curve_b", None) is None]
        if not jobs and not ghosts:
            break

        def attempt(js, gs, new_only=False):
            """바꿔 보고 나아졌으면 그대로 둔다."""
            nonlocal blobs, masks
            snap = _snap(score)
            got = [n_ for n_ in (_apply(score, s_, k_, il, h_, pm.sx, pm.sy, new_only, masks[0] > 0) for s_, k_, h_ in js) if n_ is not None]
            for g in gs:
                if g in score.arcs:
                    score.arcs.remove(g)
            if not got and not gs:
                return False
            nb, nm, _il2 = page.look()
            if _weight(nb) <= _weight(blobs) - 0.05 * il * il and len(nb) <= len(blobs):
                blobs, masks = nb, nm
                done.extend(got or [0])
                return True
            _restore(score, snap)
            return False
        ok = False
        if len(jobs) > 1 and attempt(jobs, []):
            ok = True
        else:
            for jb in jobs[:16]:
                ok = attempt([jb], []) or attempt([jb], [], True) or ok      # [v10.02] 옆 선에 입혀 나아지지 않으면 겹친 둘째 선으로
        for g in ghosts[:6]:
            ok = attempt([], [g]) or ok
        if not ok:
            break
    pair_halves(score)
    return sorted({d for d in done if d}), blobs


class _Undo:
    """바꾼 속성을 적어 두었다가 되돌린다."""

    def __init__(self):
        self.log = []

    def set(self, obj, **kw):
        for k, v in kw.items():
            self.log.append((obj, k, k in vars(obj), vars(obj).get(k)))
            setattr(obj, k, v)

    def back(self):
        for obj, k, had, v in reversed(self.log):
            if had:
                setattr(obj, k, v)
            elif k in vars(obj):
                delattr(obj, k)


def _fix_dot(score, blob, miss, il, sx, sy, u):
    """원본에만 있는 점 → 점음표의 점을 그 칸으로(두 성부가 붙어 선 자리의 아래 점)."""
    q = miss[blob["y"]:blob["y"] + blob["h"], blob["x"]:blob["x"] + blob["w"]]
    ys, xs = np.nonzero(q)
    if len(xs) < 5 or not (0.2 * il <= np.ptp(xs) + 1 <= 0.7 * il and 0.2 * il <= np.ptp(ys) + 1 <= 0.7 * il):
        return False
    cx, cy = (blob["x"] + (xs.min() + xs.max()) / 2.0) / sx, (blob["y"] + (ys.min() + ys.max()) / 2.0) / sy
    il = il / sy
    best = None
    for m in score.measures:
        for e in m.elements:
            if e.kind != "note" or not e.dotted or not e.src_bbox or e.is_grace:
                continue
            hx, hy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
            if 0.7 * il <= cx - hx <= 3.0 * il and abs(cy - hy) <= 1.05 * il and (best is None or abs(cy - hy) < best[0]):
                best = (abs(cy - hy), e, cx - hx, cy - hy)
    if best is None:
        return False
    u.set(best[1], dot_dx=float(best[2]), dot_dy=float(best[3]))
    return True


def _fix_add_dots(score, blob, miss, il, sx, sy, u):
    """[v10.02] 원본에는 점이 찍혔는데 점 없는 음으로 읽은 음·화음(Seasons of Love 22·28마디, 오 샹젤리제 16·17마디) → 점음표로."""
    y0, x0 = max(0, blob["y"] - int(0.3 * il)), max(0, blob["x"] - int(0.3 * il))
    q = miss[y0:blob["y"] + blob["h"] + int(0.3 * il), x0:blob["x"] + blob["w"] + int(0.3 * il)].astype(np.uint8)
    n, _l, st, cc = cv2.connectedComponentsWithStats(q, connectivity=8)
    dots = [((cc[j][0] + x0) / sx, (cc[j][1] + y0) / sy) for j in range(1, n)
            if 0.2 * il <= st[j][2] <= 0.6 * il and 0.2 * il <= st[j][3] <= 0.6 * il and st[j][4] >= 0.6 * st[j][2] * st[j][3]]
    big = sum(1 for j in range(1, n) if st[j][4] > 0.08 * il * il)
    if not dots or len(dots) != big or len(dots) > 4 or max(d[0] for d in dots) - min(d[0] for d in dots) > 0.35 * il / sx:
        return False
    il = il / sy
    best = None
    for m in score.measures:
        by = {}
        for e in m.elements:
            if e.kind == "note" and not e.is_grace and e.src_bbox and e.src_bbox[2]:
                by.setdefault((e.staff_no, e.voice_no, e.chord_group if e.chord_group not in (-1, None) else -id(e)), []).append(e)
        for es in by.values():
            if any(e.dotted for e in es) or len(es) != len(dots):
                continue
            es = sorted(es, key=lambda e: e.src_bbox[1])
            ds = sorted(dots, key=lambda d: d[1])
            r = max(e.src_bbox[0] + e.src_bbox[2] for e in es)
            if not 0.1 * il <= ds[0][0] - r <= 1.3 * il:
                continue
            off = max(abs(d[1] - e.src_bbox[1] - e.src_bbox[3] / 2.0) for d, e in zip(ds, es))
            if off <= 0.75 * il and (best is None or ds[0][0] - r < best[0]):
                best = (ds[0][0] - r, es, ds)
    if best is None:
        return False
    for e, d in zip(best[1], best[2]):
        u.set(e, dotted=True, dot_dx=float(d[0] - e.src_bbox[0] - e.src_bbox[2] / 2.0), dot_dy=float(d[1] - e.src_bbox[1] - e.src_bbox[3] / 2.0))
    return True


def _alter_at(score, m, e):
    """임시표가 없을 때 그 음의 반음 값 — 같은 마디에서 앞선 같은 자리의 임시표, 없으면 조표."""
    from score.model import _alter_map
    v = _alter_map(score.key_at(m.number)).get(e.step, 0)
    for q in sorted((q for q in m.elements if q.kind == "note" and q.staff_no == e.staff_no and q is not e and q.accidental and q.step == e.step
                     and q.octave == e.octave and (q.src_x or 0) < (e.src_x or 0)), key=lambda q: q.src_x or 0):
        v = {"sharp": 1, "flat": -1, "natural": 0}.get(q.accidental, v)
    return v


def _fix_accidental(score, blob, a, miss, il, sx, sy, u):
    """[v10.02] 원본에만 있는 ♯·♭·♮를 바로 오른쪽 음에 넣고(남촌 15마디), 원본에 없는데 그린 임시표는 뺀다(지금 이 순간 24마디)."""
    from omr_bridge import brush
    ns = [(m, e, e.src_bbox[0] * sx, (e.src_bbox[1] + e.src_bbox[3] / 2.0) * sy) for m in score.measures for e in m.elements
          if e.kind == "note" and not e.is_grace and e.src_bbox]
    if blob["extra"] > 1.2 * blob["miss"]:
        bx, by = blob["x"] + blob["w"] / 2.0, blob["y"] + blob["h"] / 2.0
        c = [t for t in ns if t[1].accidental and 0 < t[2] - bx < 2.2 * il and abs(t[3] - by) < 1.7 * il]
        if not c or blob["w"] > 1.9 * il or blob["h"] > 3.6 * il:
            return False
        m, e, _x, _y = min(c, key=lambda t: t[2] - bx)
        old = e.accidental
        u.set(e, accidental=None)
        u.set(e, alter=_alter_at(score, m, e))
        return old is not None
    m_ = int(0.7 * il)
    x0, y0 = max(0, blob["x"] - m_), max(0, blob["y"] - m_)
    reg = a[y0:blob["y"] + blob["h"] + m_, x0:blob["x"] + blob["w"] + m_].astype(np.uint8)
    thin = cv2.morphologyEx(a[y0:blob["y"] + blob["h"] + m_, max(0, x0 - int(3 * il)):x0 + reg.shape[1] + int(3 * il)].astype(np.uint8),
                            cv2.MORPH_OPEN, np.ones((1, max(5, int(3 * il))), np.uint8))
    o_ = x0 - max(0, x0 - int(3 * il))
    reg = cv2.morphologyEx(cv2.subtract(reg, thin[:, o_:o_ + reg.shape[1]]), cv2.MORPH_CLOSE, np.ones((max(3, int(0.25 * il)), 1), np.uint8))
    n, lab, st, _c = cv2.connectedComponentsWithStats(reg, connectivity=8)
    for j in range(1, n):
        x, y, w, h, _ar = st[j]
        if not (0.5 * il <= w <= 1.5 * il and 1.6 * il <= h <= 3.7 * il):
            continue
        sc = brush.match_templates(lab[y:y + h, x:x + w] == j, il)
        key = max(("sharp", "flat", "natural"), key=lambda k: sc.get(k, 0.0))
        if sc.get(key, 0.0) < 0.62 or sc[key] < max(sc.values()) - 0.03:
            continue
        cx, cy = x0 + x + w / 2.0, y0 + y + (h / 2.0 if key != "flat" else 0.7 * h)
        c = [t for t in ns if 0.2 * il < t[2] - cx < 2.4 * il and abs(t[3] - cy) < 0.45 * il and not t[1].accidental]
        if not c:
            continue
        _m, e, _x, _y = min(c, key=lambda t: t[2] - cx + 2 * abs(t[3] - cy))
        u.set(e, accidental=key, acc_dx=float(cx / sx - e.src_bbox[0] - e.src_bbox[2] / 2.0), alter={"sharp": 1, "flat": -1, "natural": 0}[key])
        return True
    return False


def _fix_tenuto(score, blob, miss, il, sx, sy, u):
    """[v10.02] 원본에만 있는 테누토(머리 위·아래의 짧은 가로줄 — 남촌 2·18마디)를 그 음에 붙인다."""
    q = miss[blob["y"]:blob["y"] + blob["h"], blob["x"]:blob["x"] + blob["w"]]
    ys, xs = np.nonzero(q)
    if len(xs) < 8:
        return False
    w, h = np.ptp(xs) + 1, np.ptp(ys) + 1
    if not (0.75 * il <= w <= 1.7 * il and h <= 0.35 * il and len(xs) >= 0.75 * w * h):
        return False
    cx, cy = (blob["x"] + (xs.min() + xs.max()) / 2.0) / sx, (blob["y"] + (ys.min() + ys.max()) / 2.0) / sy
    best = None
    for m in score.measures:
        for e in m.elements:
            if e.kind != "note" or e.is_grace or not e.src_bbox:
                continue
            hx, hy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
            if abs(hx - cx) < 0.6 * il / sx and 0.7 * il / sy < abs(hy - cy) < 5.0 * il / sy and (best is None or abs(hy - cy) < best[0]):
                best = (abs(hy - cy), e, cx - hx, cy - hy)
    if best is None or any(z.get("kind") == "tenuto" for z in best[1].articulations or []):
        return False
    u.set(best[1], articulations=list(best[1].articulations or []) + [
        {"kind": "tenuto", "above": bool(best[3] < 0), "dx": float(best[2]), "dy": float(best[3])}])
    return True


def _fix_hook(score, blob, miss, il, sx, sy, u):
    """[v10.02] 원본에는 반쪽 빔이 있는데 온 빔 하나로만 읽은 음(Seasons of Love 28마디: 점8분 + 16분) → 16분으로."""
    if not (0.4 * il <= blob["w"] <= 1.7 * il and 0.25 * il <= blob["h"] <= 1.3 * il):
        return False
    x0, x1, cy = blob["x"] / sx, (blob["x"] + blob["w"]) / sx, (blob["y"] + blob["h"] / 2.0) / sy
    il = il / sy
    for m in score.measures:
        es = [e for e in m.elements if e.kind == "note" and not e.is_grace and e.duration_base == 8 and e.beam_group not in (-1, None)
              and getattr(e, "src_stem", None) and e.src_bbox
              and min(abs(e.src_stem[0] - x0), abs(e.src_stem[0] - x1)) < 0.4 * il and e.src_stem[1] - 0.3 * il <= cy <= e.src_stem[2] + 0.3 * il]
        if not es:
            continue
        s = es[0]
        mem = [e for e in m.elements if e is s or (s.chord_group not in (-1, None) and e.chord_group == s.chord_group and e.staff_no == s.staff_no)]
        if any(e.dotted for e in mem):
            continue
        for e in mem:
            u.set(e, duration_base=16, src_beams=list(getattr(e, "src_beams", None) or []) + [(float(x0), float(cy), float(x1), float(cy), 0.45 * il)],
                  _orig=(e.step, e.octave, 16, e.src_x))
        return True
    return False


def _fix_flag(score, blob, a, il, sx, sy, u):
    """[v10.03] 원본에 꼬리가 있는데 4분(8분)으로 읽은 음(어이얼어자리 7마디) → 꼬리 수대로."""
    from .ink_check import _flag_strokes
    g = np.where(a > 0, 0, 255).astype(np.uint8)
    cx, cy = blob["x"] + blob["w"] / 2.0, blob["y"] + blob["h"] / 2.0
    if abs(sx - 1) > 1e-6 or abs(sy - 1) > 1e-6:
        return False
    for m in score.measures:
        for e in m.elements:
            st = getattr(e, "src_stem", None)
            if e.kind != "note" or e.is_grace or e.duration_base not in (4, 8) or e.beam_group not in (-1, None) or not st or not e.src_bbox:
                continue
            up = e.src_bbox[1] + e.src_bbox[3] / 2.0 > (st[1] + st[2]) / 2.0
            tip = st[1] if up else st[2]
            if not (-0.2 * il < cx - st[0] < 1.5 * il and -0.4 * il < (cy - tip) * (1 if up else -1) < 2.6 * il):
                continue
            k = _flag_strokes(g, e, il) or 0
            b = 4 * 2 ** k
            if not 1 <= k <= 2 or b <= e.duration_base:
                continue
            for q in [q for q in m.elements if q is e or (e.chord_group not in (-1, None) and q.chord_group == e.chord_group and q.staff_no == e.staff_no)]:
                u.set(q, duration_base=b, _orig=(q.step, q.octave, b, q.src_x))
            return True
    return False


def _fix_pitch(score, blob, a, il, sx, sy, u, d):
    """[v10.03] 머리가 원본보다 반 칸 위나 아래에 그려진 음(울게 하소서 26마디: 덧줄에 걸린 빈 머리 C4를 D4로) → 한 자리 옮겨 본다."""
    if blob["w"] > 3.0 * il or blob["h"] > 3.0 * il:
        return False
    cx, cy = (blob["x"] + blob["w"] / 2.0) / sx, (blob["y"] + blob["h"] / 2.0) / sy
    c = [(m, e) for m in score.measures for e in m.elements if e.kind == "note" and not e.is_grace and e.src_bbox and not e.accidental
         and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 1.0 * il / sx and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cy) < 1.1 * il / sy]
    if not c:
        return False
    m, e = min(c, key=lambda t: abs(t[1].src_bbox[1] + t[1].src_bbox[3] / 2.0 - cy))
    stp = "CDEFGAB"
    v = e.octave * 7 + stp.index(e.step) - d                  # d: 아래로 +1
    x, y, w, h = e.src_bbox
    if any(q is not e and q.kind == "note" and q.staff_no == e.staff_no and q.step == stp[v % 7] and q.octave == v // 7 and q.src_bbox
           and abs(q.src_bbox[0] - x) < w for q in m.elements):
        return False
    u.set(e, step=stp[v % 7], octave=v // 7, src_bbox=(x, int(round(y + d * il / 2.0 / sy)), w, h))
    u.set(e, alter=_alter_at(score, m, e), _orig=(e.step, e.octave, e.duration_base, e.src_x))
    return True


def _fix_ghost_arc(score, blob, il, sx, sy, u):
    """[v10.03] 원본에 없는데 그린 선(농부가 8마디 꾸밈음 앞, 나의 태양 7마디 줄 머리) — 그 선을 지워 본다."""
    r = (blob["x"] - 3, blob["y"] - 3, blob["x"] + blob["w"] + 3, blob["y"] + blob["h"] + 3)
    where = {id(e): m for m in score.measures for e in m.elements}

    def hits(c):
        x, y = _curve_pts(tuple(v * (sx if i % 2 == 0 else sy) for i, v in enumerate(c)), 60)
        return ((x > r[0]) & (x < r[2]) & (y > r[1]) & (y < r[3])).mean()
    best = None
    for q in score.arcs:
        for k in ("src_curve", "src_curve_a", "src_curve_b"):
            v = getattr(q, k, None)
            z = hits(v) if v is not None else 0
            if v is None and k != "src_curve":                # 잰 적 없는 반쪽: 줄 머리·줄 끝에 관례대로 그려진다
                e = q.start if k.endswith("a") else q.stop
                ms, me = where.get(id(q.start)), where.get(id(q.stop))
                if ms is None or me is None or ms.system == me.system or not e.src_bbox or getattr(q, "no_half_" + k[-1], False):
                    continue
                hx, hy = (e.src_bbox[0] + e.src_bbox[2] / 2.0) * sx, (e.src_bbox[1] + e.src_bbox[3] / 2.0) * sy
                z = 0.55 if abs(hy - (r[1] + r[3]) / 2.0) < 2.2 * il and (0 < hx - r[0] < 5 * il if k.endswith("b") else 0 < r[2] - hx) and r[2] - r[0] > 1.2 * il else 0
            if z > (0.18 if k == "src_curve" else 0.35) and (best is None or z > best[0]):
                best = (z, q, k)
    if best is None:
        return False
    _z, q, k = best
    if k == "src_curve":
        u.set(score, arcs=[a for a in score.arcs if a is not q])
    else:
        u.set(q, **{"no_half_" + k[-1]: True})
    return True


def _fix_tuplet(score, blob, a, miss, il, sx, sy, u):
    """원본에 없는 자리에 그린 잇단 숫자 → 원본의 3을 찾아 그 자리로, 어디에도 없으면 숨긴다."""
    from omr_bridge import brush
    from score.model import tuplet_groups
    bx, by = blob["x"] + blob["w"] / 2.0, blob["y"] + blob["h"] / 2.0
    best = None
    for m in score.measures:
        for els, _c in tuplet_groups(m.elements):
            els = [e for e in els if e.src_bbox]
            if not els or els[0].tup_actual != 3 or getattr(els[0], "tup_hide", False):
                continue
            gx = sum(e.src_bbox[0] + e.src_bbox[2] / 2.0 for e in els) / len(els) * sx
            gy = sum(e.src_bbox[1] + e.src_bbox[3] / 2.0 for e in els) / len(els) * sy
            if abs(gx - bx) < 4.0 * il and abs(gy - by) < 9 * il and (best is None or abs(gx - bx) < best[0]):
                best = (abs(gx - bx), els, gx, gy)
    if best is None:
        return False
    _d, els, gx, gy = best
    x0 = int(max(0, min(e.src_bbox[0] for e in els) * sx - 1.0 * il))
    x1 = int(max(e.src_bbox[0] + e.src_bbox[2] for e in els) * sx + 1.0 * il)
    y0, y1 = int(max(0, gy - 9 * il)), int(gy + 9 * il)
    found = None
    reg = cv2.dilate(miss[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8)) & a[y0:y1, x0:x1].astype(np.uint8)
    tp = brush.find_tuplet3(reg > 0, il) if reg.any() else None
    if tp and tp[0] >= 0.62:
        found = (x0 + tp[1], y0 + tp[2])
    if found:
        h = els[0].src_bbox
        u.set(els[0], tup_src=(float((found[0] - gx) / sx), float(found[1] / sy - (h[1] + h[3] / 2.0))))
    else:
        u.set(els[0], tup_hide=True)
    return True


def _fix_dynamic(score, blob, a, il, sx, sy, u):
    """[v10.05] 원본에만 있는 셈여림(그 보표의 음을 못 읽어 붙일 데가 없던 것 — 오 내 사랑 30마디 p) → 가까운 음에 붙인다."""
    from omr_bridge import brush
    if not (0.8 * il <= blob["h"] <= 2.8 * il and 0.8 * il <= blob["w"] <= 4.5 * il):
        return False
    sc = {k: v for k, v in brush.match_templates(a[blob["y"]:blob["y"] + blob["h"], blob["x"]:blob["x"] + blob["w"]] > 0, il).items()}
    key = max(sc, key=sc.get) if sc else None
    if not key or not key.startswith("dyn:") or sc[key] < 0.7:
        return False
    cx, cy = (blob["x"] + blob["w"] / 2.0) / sx, (blob["y"] + blob["h"] / 2.0) / sy
    c = [(abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) + 0.4 * abs(e.src_bbox[1] - cy), id(e), e) for m in score.measures for e in m.elements
         if e.kind == "note" and not e.is_grace and e.src_bbox and not e.dynamic and abs(e.src_bbox[0] - cx) < 4 * il / sx and abs(e.src_bbox[1] - cy) < 9 * il / sy]
    if not c:
        return False
    u.set(min(c)[2], dynamic={"key": key[4:], "x": float(cx), "y": float(cy), "auto": True})
    return True


def _fix_mark(score, blob, a, il, sx, sy, u):
    """원본에만 있는 악센트류 → 바로 위·아래 음에 붙인다(가사에 붙어 글자로 여겨진 것 포함)."""
    from omr_bridge import brush
    m_ = int(0.8 * il)
    x0, y0 = max(0, blob["x"] - m_), max(0, blob["y"] - m_)
    reg = a[y0:blob["y"] + blob["h"] + m_, x0:blob["x"] + blob["w"] + m_].astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(reg, connectivity=8)
    for j in range(1, n):
        x, y, w, h, _ar = st[j]
        if not (0.8 * il <= w <= 2.2 * il and 0.5 * il <= h <= 1.8 * il):
            continue
        if x0 + x + w <= blob["x"] or x0 + x >= blob["x"] + blob["w"] or y0 + y + h <= blob["y"] or y0 + y >= blob["y"] + blob["h"]:
            continue
        sc = brush.match_templates(lab[y:y + h, x:x + w] == j, il)
        key = max(sc, key=sc.get) if sc else None
        if key not in ("accent", "marcato") or sc[key] < 0.72:
            continue
        cx, cy = (x0 + x + w / 2.0) / sx, (y0 + y + h / 2.0) / sy
        best = None
        for m in score.measures:
            for e in m.elements:
                if e.kind != "note" or e.is_grace or not e.src_bbox:
                    continue
                hx, hy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
                if abs(hx - cx) < 1.0 * il / sx and abs(hy - cy) < 6.5 * il / sy and (best is None or abs(hy - cy) < best[0]):
                    best = (abs(hy - cy), e, cx - hx, cy - hy)
        if best is None or any(q.get("kind") == key for q in best[1].articulations or []):
            return False
        u.set(best[1], articulations=list(best[1].articulations or []) + [
            {"kind": key, "above": bool(best[3] < 0), "dx": float(best[2]), "dy": float(best[3])}])
        return True
    return False


def _shift(orig, ren, r):
    """ren을 가로로 얼마나 밀면 orig에 가장 잘 겹치나(-r~r px). 나아지지 않으면 0."""
    best = (int((orig & ren).sum()), 0)
    for dx in range(-r, r + 1):
        t = np.zeros_like(ren)
        if dx >= 0:
            t[:, dx:] = ren[:, :ren.shape[1] - dx]
        else:
            t[:, :dx] = ren[:, -dx:]
        v = int((orig & t).sum())
        if v > best[0] * 1.02:
            best = (v, dx)
    return best[1]


def _fix_time(score, blob, a, b, il, sx, sy, staff_groups, u):
    """자리가 조금 어긋난 박자표(마디 머리·줄 머리·줄 끝 예고) → 가로로 맞춘다."""
    cx = blob["x"] + blob["w"] / 2.0
    p_ = int(0.15 * il)                                    # 지금 그려진 숫자의 가운데
    rb = b[blob["y"]:blob["y"] + blob["h"], max(0, blob["x"] - p_):blob["x"] + blob["w"] + p_].astype(np.uint8)
    rb = cv2.subtract(rb, cv2.morphologyEx(rb, cv2.MORPH_OPEN, np.ones((1, max(5, int(1.8 * il))), np.uint8)))
    cs = np.nonzero(rb.sum(0) >= 2)[0]
    drawn = max(0, blob["x"] - p_) + (cs.min() + cs.max()) / 2.0 if len(cs) else cx
    spots = [(m.ts_src_x, lambda v, m=m: u.set(m, ts_src_x=v)) for m in score.measures if getattr(m, "ts_src_x", None) is not None]
    for sid, per in (getattr(score, "header_x", None) or {}).items():
        for sn, d in per.items():
            for k in ("tail_ts", "time"):
                if (d or {}).get(k) is not None and not isinstance(d[k], list):
                    def put(v, sid=sid, sn=sn, k=k):
                        h = {p: {q: dict(r or {}) for q, r in t.items()} for p, t in score.header_x.items()}
                        h[sid][sn][k] = v
                        u.set(score, header_x=h)
                    spots.append((d[k], put))
    for m in score.measures:                                # 자리를 잰 적이 없는 것: 지금 그려진 자리에서 출발한다
        if m.number == blob["measure"] and getattr(m, "time_sig_change", None) and getattr(m, "ts_src_x", None) is None:
            spots.append((drawn / sx, lambda v, m=m: u.set(m, ts_src_x=v)))
    def past_end(sid):
        """그 줄의 마지막 마디선보다 오른쪽인가(줄 끝 예고 자리)"""
        b_ = [getattr(m, "_src_bounds", None) for m in score.measures if m.system == sid]
        b_ = [q[1] for q in b_ if q and q[1] < 1e8]
        return bool(b_) and cx > max(b_) * sx
    if blob["measure"] is None or any(past_end(sid) for sid in (staff_groups or {})):
        for sid, grp in (staff_groups or {}).items():
            if blob["measure"] is not None and not past_end(sid):
                continue
            last = max((m.number for m in score.measures if m.system == sid), default=None)
            nxt = next((m for m in score.measures if last is not None and m.number == last + 1), None)
            cy = (blob["y"] + blob["h"] / 2.0) / sy
            if nxt is None or not getattr(nxt, "time_sig_change", None) or not grp[0][0] <= cy <= grp[-1][4] \
                    or ((((getattr(score, "header_x", None) or {}).get(sid) or {}).get(1)) or {}).get("tail_ts") is not None:
                continue

            def put(v, sid=sid):
                h = {p: {q: dict(r or {}) for q, r in t.items()} for p, t in (getattr(score, "header_x", None) or {}).items()}
                h.setdefault(sid, {}).setdefault(1, {})["tail_ts"] = v
                u.set(score, header_x=h)
            spots.append((drawn / sx, put))
    y0, y1 = max(0, blob["y"] - int(il)), blob["y"] + blob["h"] + int(il)
    k = np.ones((1, max(5, int(3 * il))), np.uint8)
    for x, put in spots:
        if abs(x * sx - cx) > 2.0 * il:
            continue
        x0, x1 = int(max(0, blob["x"] - 0.5 * il)), int(blob["x"] + blob["w"] + 0.5 * il)      # 옆의 마디선·조표는 넣지 않는다
        o, r = (cv2.subtract(q, cv2.morphologyEx(q, cv2.MORPH_OPEN, k)) > 0 for q in
                (a[y0:y1, x0:x1].astype(np.uint8), b[y0:y1, x0:x1].astype(np.uint8)))
        dx = _shift(o, r, int(1.2 * il))
        if dx:
            put(float(x + dx / sx))
            return True
    return False


def _fix_tail_key(score, blob, a, b, il, sx, sy, staff_groups, u):
    """[v10.02] 줄 끝 예고 조표가 조금 어긋난 것(너에게 16마디 뒤 ♮·♭♭) → 가로로 통째로 맞춘다."""
    cy = (blob["y"] + blob["h"] / 2.0) / sy
    for sid, grp in (staff_groups or {}).items():
        ys = grp[0]
        last = max((m.number for m in score.measures if m.system == sid), default=None)
        nxt = next((m for m in score.measures if last is not None and m.number == last + 1), None)
        lm = next((m for m in score.measures if m.number == last), None)
        bd = getattr(lm, "_src_bounds", None) if lm is not None else None
        h = getattr(score, "header_x", None) or {}
        if nxt is None or getattr(nxt, "key_change", None) is None or not bd or bd[1] > 1e8 or not ys[0] - 2 * il / sy <= cy <= ys[4] + 2 * il / sy \
                or blob["x"] < bd[1] * sx or ((h.get(sid) or {}).get(1) or {}).get("tail_key_dx") is not None:
            continue
        x0, x1 = int(bd[1] * sx + 0.9 * il), a.shape[1]
        y0, y1 = int(max(0, ys[0] * sy - 2 * il)), int(ys[4] * sy + 1.5 * il)
        k = np.ones((1, max(5, int(2.2 * il))), np.uint8)
        o, r = (cv2.subtract(q, cv2.morphologyEx(q, cv2.MORPH_OPEN, k)) > 0 for q in (a[y0:y1, x0:x1].astype(np.uint8), b[y0:y1, x0:x1].astype(np.uint8)))
        dx = _shift(o, r, int(1.2 * il))
        if dx:
            n = {p: {q: dict(v or {}) for q, v in t.items()} for p, t in h.items()}
            n.setdefault(sid, {}).setdefault(1, {})["tail_key_dx"] = float(dx / sx)
            u.set(score, header_x=n)
            return True
    return False


def _fix_rest(score, blob, a, il, sx, sy, u):
    """엉뚱한 높이에 그린 쉼표 → 같은 세로줄에서 원본의 쉼표를 찾아 그 자리로."""
    from omr_bridge import brush
    bx, by = blob["x"] + blob["w"] / 2.0, blob["y"] + blob["h"] / 2.0
    for m in score.measures:
        for e in m.elements:
            if e.kind != "rest" or not e.src_bbox or e.duration_base not in (4, 8, 16):
                continue
            x, y, w, h = e.src_bbox
            if abs((x + w / 2.0) * sx - bx) > 1.2 * il or abs((y + h / 2.0) * sy - by) > 7 * il:
                continue
            x0, y0 = int(max(0, x * sx - 1.0 * il)), int(max(0, by - 9 * il))
            wide = a[y0:int(by + 9 * il), max(0, x0 - int(3 * il)):int((x + w) * sx + 4 * il)].astype(np.uint8)
            thin = cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((1, max(5, int(3 * il))), np.uint8))      # 오선 — 쉼표와 겹친 곳은 메운다
            wide = cv2.morphologyEx(cv2.subtract(wide, thin), cv2.MORPH_CLOSE, np.ones((max(3, int(0.25 * il)), 1), np.uint8))
            o_ = x0 - max(0, x0 - int(3 * il))
            reg = wide[:, o_:o_ + int(w * sx + 2.0 * il)]
            n, lab, st, _c = cv2.connectedComponentsWithStats(reg, connectivity=8)
            hit = None
            for j in range(1, n):
                qx, qy, qw, qh, _ar = st[j]
                if not (0.6 * il <= qw <= 1.7 * il and 1.3 * il <= qh <= 3.6 * il):
                    continue
                if brush.match_templates(lab[qy:qy + qh, qx:qx + qw] == j, il).get(f"rest:{e.duration_base}", 0.0) >= 0.62:
                    d = abs(y0 + qy + qh / 2.0 - by)
                    if d > 0.6 * il and (hit is None or d < hit[0]):
                        hit = (d, (int((x0 + qx) / sx), int((y0 + qy) / sy), int(qw / sx), int(qh / sy)))
            if hit:
                u.set(e, src_bbox=hit[1], src_x=hit[1][0], synthetic=False, rest_in_print=True)
                return True
    return False


def fix_marks(pm, bgr, blobs):
    """이음줄 말고 남은 차이 — 점·잇단 숫자·악센트·박자표 자리·쉼표 높이. 하나씩 고쳐 보고 나아질 때만. 반환: 고친 마디들."""
    page = _Page(pm, bgr)
    score, sx, sy = pm.score, pm.sx, pm.sy
    blobs, masks, il = page.look()
    done, tried = [], set()
    for _ in range(12):
        a, b, miss, extra, _t = masks
        hit = False
        for q in blobs:
            key = (q["x"] // 4, q["y"] // 4)
            if key in tried:
                continue
            tried.add(key)
            for fn in ((lambda u: _fix_add_dots(score, q, miss, il, sx, sy, u)) if q["miss"] > 2 * q["extra"] and q["w"] < 1.4 * il else None,
                       (lambda u: _fix_tenuto(score, q, miss, il, sx, sy, u)) if q["miss"] > 2 * q["extra"] and q["h"] < 1.2 * il else None,
                       (lambda u: _fix_accidental(score, q, a, miss, il, sx, sy, u)) if q["h"] > 0.6 * il and q["w"] < 3.0 * il else None,
                       (lambda u: _fix_hook(score, q, miss, il, sx, sy, u)) if q["miss"] > 2 * q["extra"] else None,
                       (lambda u: _fix_dot(score, q, miss, il, sx, sy, u)) if q["miss"] > 2 * q["extra"] and q["w"] < 1.4 * il else None,
                       (lambda u: _fix_mark(score, q, a, il, sx, sy, u)) if q["miss"] > 2 * q["extra"] else None,
                       (lambda u: _fix_dynamic(score, q, a, il, sx, sy, u)) if q["miss"] > 5 * q["extra"] else None,
                       (lambda u: _fix_time(score, q, a, b, il, sx, sy, pm.staff_groups, u)) if q["miss"] and q["extra"] and q["h"] > 1.2 * il else None,
                       (lambda u: _fix_flag(score, q, a, il, sx, sy, u)) if q["miss"] > 2 * q["extra"] else None,
                       (lambda u: _fix_pitch(score, q, a, il, sx, sy, u, 1)) if q["miss"] and q["extra"] else None,
                       (lambda u: _fix_pitch(score, q, a, il, sx, sy, u, -1)) if q["miss"] and q["extra"] else None,
                       (lambda u: _fix_ghost_arc(score, q, il, sx, sy, u)) if q["extra"] > 1.2 * q["miss"] and q["w"] > 0.8 * il else None,
                       (lambda u: _fix_tail_key(score, q, a, b, il, sx, sy, pm.staff_groups, u)) if q["miss"] and q["extra"] else None,
                       (lambda u: _fix_rest(score, q, a, il, sx, sy, u)) if q["extra"] > 2 * q["miss"] and q["h"] > 1.0 * il else None,
                       (lambda u: _fix_tuplet(score, q, a, miss, il, sx, sy, u))
                       if q["h"] < 2.6 * il and q["w"] < 3.2 * il else None):
                if fn is None:
                    continue
                u = _Undo()
                if not fn(u):
                    continue
                nb, nm, _i = page.look()
                if _weight(nb) <= _weight(blobs) - 0.05 * il * il and (len(nb) <= len(blobs) or _weight(nb) <= 0.65 * _weight(blobs)):
                    blobs, masks, hit = nb, nm, True
                    done.append(q["measure"])
                    break
                u.back()
            if hit:
                break
        if not hit:
            break
    return sorted({d for d in done if d})


def fix_hidden(pm, bgr):
    """글자 띠에 가려진 셈여림·숨표·악센트를 넣는다(verify.hidden_symbols). 그려 보아 원본과 겹치지 않으면 되돌린다. 반환: 마디들."""
    page = _Page(pm, bgr)
    score, sx, sy = pm.score, pm.sx, pm.sy
    _b, masks, il = page.look()
    todo, out = page.vf.hidden_symbols(page.pd, masks, 0.87), []          # 넣어 본 뒤 원본과 겹치는지 다시 확인하므로 조금 느슨하게
    for q in todo:
        cx, cy = (q["x"] + q["w"] / 2.0) / sx, (q["y"] + q["h"] / 2.0) / sy
        px = (q["x"] + q["w"] / 2.0, q["y"] + q["h"] / 2.0)
        sid, sn = min(((sid, k + 1, max(ys[0] * sy - px[1], px[1] - ys[4] * sy, 0.0)) for sid, g in pm.staff_groups.items()
                       for k, ys in enumerate(g)), key=lambda t: t[2])[:2]
        ns = [(m, e, e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0) for m in score.measures if m.system == sid
              for e in m.elements if e.kind == "note" and not e.is_grace and e.src_bbox and e.staff_no == sn]
        u = _Undo()
        if q["key"].startswith("dyn:"):
            c = [t for t in ns if not t[1].dynamic and abs(t[2] - cx) < 5 * il / sx]
            if not c:
                continue
            m, e, _x, _y = min(c, key=lambda t: abs(t[2] - cx))
            u.set(e, dynamic={"key": q["key"][4:], "x": float(cx), "y": float(cy), "auto": True})
        else:
            c = [t for t in ns if (0 < cx - t[2] < 40 * il / sx if q["key"] == "breath" else abs(cx - t[2]) < 0.9 * il / sx)]
            if not c:
                continue
            m, e, hx, hy = (max(c, key=lambda t: t[2]) if q["key"] == "breath" else min(c, key=lambda t: abs(t[3] - cy)))
            if any(z.get("kind") == q["key"] for z in e.articulations or []) or (q["key"] != "breath" and abs(hy - cy) > 5 * il / sy):
                continue
            u.set(e, articulations=list(e.articulations or []) + [
                {"kind": q["key"], "above": bool(cy < hy), "dx": float(cx - hx), "dy": float(cy - hy)}])
        _nb, nm, _i = page.look()
        d = cv2.dilate(nm[1][q["y"]:q["y"] + q["h"], q["x"]:q["x"] + q["w"]].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if (d & q["mask"]).sum() >= 0.7 * q["mask"].sum():
            out.append(m.number)
        else:
            u.back()
    return sorted(set(out))


def _local_gain(old, new, no):
    """[v10.10] 이 마디의 차이가 준 만큼에서, 다른 마디에 새로 생긴 차이만 뺀 값. 글자로 보고 덮어 두었던 곳이 다시 드러나
    이미 있던 다른 마디의 차이가 커 보이는 것은 세지 않는다(아시나요 21마디)."""
    hit = lambda q: any(q["x"] < p["x"] + p["w"] and p["x"] < q["x"] + q["w"] and q["y"] < p["y"] + p["h"] and p["y"] < q["y"] + q["h"] for p in old)
    a = _weight([q for q in old if q["measure"] == no]) - _weight([q for q in new if q["measure"] == no])
    return a - _weight([q for q in new if q["measure"] != no and not hit(q)])


def fix_measures(pm, bgr, gray, blobs):
    """[v10.05] 음표가 남거나 어긋난 마디를 원본에서 처음부터 다시 읽는다(rebuild). 다시 그려 차이가 뚜렷이 줄 때만. 반환: 마디들."""
    from omr_bridge import rebuild as rb
    from score import editing as ed
    page = _Page(pm, bgr)
    score, sy = pm.score, pm.sy
    by_no = {m.number: m for m in score.measures}
    blobs, _m, il = page.look()
    good = ("ok", "anacrusis", "time_change")

    def bad():
        return {k for k, v in ed.validate(score).items() if v[0] not in good}
    todo = {}
    bad0 = bad()
    for q in blobs:
        m = by_no.get(q["measure"])
        if m is None or m.system not in pm.staff_groups:
            continue
        cy = q["y"] + q["h"] / 2.0
        sn, d = min(((k + 1, max(ys[0] * sy - cy, cy - ys[4] * sy, 0.0)) for k, ys in enumerate(pm.staff_groups[m.system])), key=lambda t: t[1])
        if d < 4.5 * il:
            k = (m.number, sn)
            todo[k] = todo.get(k, 0) + q["miss"] + q["extra"]
    for no in bad0:                                       # 그림은 같아도 성부를 잘못 나눠 박자가 틀린 마디
        m = by_no.get(no)
        for sn in range(1, len(pm.staff_groups.get(m.system) or []) + 1):
            todo.setdefault((no, sn), 0)
    # [v10.40] 글꼴로 읽은 기호와 어긋난 마디: 그림 차이가 작아도 다시 읽는다
    gl = getattr(score, "_glyphs", None) or []
    fonts = sum(1 for g in gl if g["key"] == "head") >= 10
    mis = {}
    if fonts:
        from omr_bridge import glyph_sync as gs
        for m in score.measures:
            for sn in range(1, len(pm.staff_groups.get(m.system) or []) + 1):
                v = gs.mismatch(score, gray, gl, pm.staff_groups, m, sn)
                if v:
                    mis[(m.number, sn)] = v
                    todo.setdefault((m.number, sn), 0)
    out = []
    band = {}                                             # 줄마다 지금 상태의 비교 결과

    def now(sid):
        if sid not in band:
            band[sid] = page.look(sid)[0]
        return band[sid]
    for (no, sn), w in sorted(todo.items(), key=lambda t: -t[1]):
        if w < 0.45 * il * il and no not in bad0 and (no, sn) not in mis:
            continue
        m = by_no[no]
        old = now(m.system)
        s = rb.snapshot(score, m)
        try:
            ok = rb.rebuild(score, gray, pm.staff_groups, m, sn)
        except Exception:
            import traceback
            traceback.print_exc()
            ok = False
        if ok:
            nb, _m, _i = page.look(m.system)
            b1 = bad()
            gain = max(_weight(old) - _weight(nb), _local_gain(old, nb, no))
            if gain >= 3.0 * il * il and b1 - bad0 <= {no, min(by_no)}:      # 첫 마디(못갖춘마디 여부)는 끝 마디 길이에 따라 표시가 바뀐다 · [v10.10] 빠진 음을 많이 되찾았다 — 다른 보표가 아직 덜 채워져 박자 표시가 바뀐 것은 뒤에서 본다
                band[m.system], bad0 = nb, b1
                out.append(no)
                continue
            if (no, sn) in mis and b1 <= bad0 and gain >= -0.15 * il * il and gs.mismatch(score, gray, gl, pm.staff_groups, m, sn) < mis[(no, sn)]:
                band[m.system], bad0 = nb, b1
                out.append(no)
                continue
            if len(b1) <= len(bad0) and (gain >= 0.3 * il * il or (gain >= 0 and len(b1) < len(bad0))):
                band[m.system], bad0 = nb, b1
                out.append(no)
                continue
        rb.restore(score, m, s)
    for no, sn in sorted(mis):                            # 그래도 빠진 2분·온음표 머리는 하나씩
        m = by_no[no]
        old, s = now(m.system), rb.snapshot(score, m)
        try:
            k = gs.add_heads(score, gray, gl, pm.staff_groups, m, sn)
        except Exception:
            import traceback
            traceback.print_exc()
            k = 0
        if k:
            nb, b1 = page.look(m.system)[0], bad()
            if b1 <= bad0 and _weight(nb) < _weight(old):
                band[m.system], bad0 = nb, b1
                out.append(no)
                continue
        rb.restore(score, m, s)
    for no in sorted(bad0):                               # 보표 하나씩으로는 박자가 맞지 않던 마디는 모든 보표를 함께 바꿔 본다
        m = by_no[no]
        old = now(m.system)
        s = rb.snapshot(score, m)
        try:
            ok = [rb.rebuild(score, gray, pm.staff_groups, m, sn) for sn in range(1, len(pm.staff_groups.get(m.system) or []) + 1)]
        except Exception:
            ok = []
        if sum(ok) >= 2:
            b1 = bad()
            if len(b1) < len(bad0):
                nb, _m, _i = page.look(m.system)
                if _weight(nb) <= _weight(old):
                    band[m.system], bad0 = nb, b1
                    out.append(no)
                    continue
        rb.restore(score, m, s)
    return sorted(set(out))


def run(pm, bgr, gray=None):
    """page_builder가 쪽을 다 만든 뒤 부른다. 반환: 안내 글 목록."""
    if not pm.score.measures or not pm.staff_groups:
        return []
    out = []
    got = fix_hidden(pm, bgr)
    if got:
        out.append("글자 사이에 가려진 셈여림·숨표를 넣었습니다: " + ", ".join(f"{q}마디" for q in got))
    got, blobs = fix_arcs(pm, bgr)
    if got:
        out.append("원본과 겹쳐 보고 이음줄·붙임줄을 원본 선대로 고쳤습니다: " + ", ".join(f"{q}마디" for q in got))
    if gray is not None:
        try:
            from omr_bridge import finetune as _ft0
            _ft0.voices_by_stem(pm.score)                     # 성부만 다시 나누면 되는 마디는 먼저 끝낸다
        except Exception:
            pass
        got = fix_measures(pm, bgr, gray, blobs)
        if got:
            out.append("음표가 빠지거나 어긋난 마디를 원본에서 다시 읽었습니다: " + ", ".join(f"{q}마디" for q in got))
            fix_hidden(pm, bgr)                                # 붙일 음이 없어 못 넣은 셈여림(오 내 사랑 30마디 p)
            _g2, blobs = fix_arcs(pm, bgr)
    if blobs:
        n_arcs = len(pm.score.arcs)
        got = fix_marks(pm, bgr, blobs)
        if len(pm.score.arcs) < n_arcs:                       # [v10.50] 잘못 잰 선을 지운 자리에 진짜 선이 남아 있을 수 있다: 원본에서 다시 잰다(가시 9마디 붙임줄)
            fix_arcs(pm, bgr)
        if got:
            out.append("원본과 겹쳐 보고 점·숫자·쉼표의 자리를 고쳤습니다: " + ", ".join(f"{q}마디" for q in got))
    try:
        from omr_bridge import finetune as _ft
        _ft.voices_by_stem(pm.score)                          # [v10.03]
    except Exception:
        pass
    return out
