# ---------------------------------------------------------------------------
# [v10.0] 마지막 다듬기 — 뜻은 맞게 읽었는데 모양·자리가 원본과 조금 다른 것을 원본 잉크에서 재어 맞춘다.
#   · 반쪽 빔의 길이와 방향            · 꾸밈음의 기둥 끝과 빗금 자리
#   · 기둥에서 떨어져 읽힌 머리          · 늦게 되살린 음이 든 셋잇단의 숫자 자리
#   · 괄호로 싼 숨표의 괄호            · 국악식 박자표 아래 음표의 자리
# 음의 높이·길이는 바꾸지 않는다. 좌표는 모두 악보(인식) 화소.
# ---------------------------------------------------------------------------
import numpy as np
import cv2


def _il(ys):
    return (ys[4] - ys[0]) / 4.0


def _runs(col):
    d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def measure_hooks(score, gray, staff_groups):
    """반쪽 빔(점8분+16분의 16분 쪽 등)을 Audiveris가 빔으로 읽지 못한 음(실습실 오 내 사랑 14·21마디: 길이를 짐작해 길게 그림) —
    온 빔 아래(위)에서 기둥에 붙은 굵은 토막을 찾아 그 길이를 src_beams에 넣는다. 반환: 잰 수."""
    from score import layout as sl
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        by = {}
        for e in m.elements:
            if e.kind == "note" and not e.is_grace and e.src_bbox and e.beam_group not in (-1, None) \
                    and e.staff_no - 1 < len(grp):
                by.setdefault((e.staff_no, e.beam_group), []).append(e)
        for (sn, _g), al in by.items():
            il = _il(grp[sn - 1])
            # [v10.1] 빔·기둥이 묶음의 한 음에만 적혀 있어도 재도록 — 온 빔은 묶음 전체에서, 기둥이 없으면 머리 가장자리에서
            main = max((b for e in al for b in (getattr(e, "src_beams", None) or [])), key=lambda t: abs(t[2] - t[0]), default=None)
            if main is None and len(al) >= 2 and all(getattr(e, "src_stem", None) and e.src_bbox for e in al):
                # [v10.03] 빔 자리를 모르면 기둥 끝을 이은 선에서 반 굵기 안쪽(울게 하소서 7마디)
                u_ = {(e.src_bbox[1] + e.src_bbox[3] / 2.0) > (e.src_stem[1] + e.src_stem[2]) / 2.0 for e in al}
                q_ = sorted((e.src_stem for e in al), key=lambda t: t[0])
                if len(u_) == 1 and q_[-1][0] - q_[0][0] >= il:
                    z_ = 1 if True in u_ else 2
                    o_ = 0.25 * il * (1 if z_ == 1 else -1)
                    main = (float(q_[0][0]), float(q_[0][z_] + o_), float(q_[-1][0]), float(q_[-1][z_] + o_), 0.5 * il)
            if main is None or abs(main[2] - main[0]) < il:
                continue
            ups = {(e.src_bbox[1] + e.src_bbox[3] / 2.0) > (main[1] + main[3]) / 2.0 for e in al}
            if len(ups) != 1:
                continue
            up = ups.pop()

            def sx(e):
                st = getattr(e, "src_stem", None)
                return st[0] if st else float(e.src_bbox[0] + (e.src_bbox[2] - 1 if up else 1))
            d = {}
            for e in sorted(al, key=lambda e: getattr(e, "src_stem", None) is None):
                if not any(abs(k - sx(e)) < 0.35 * il for k in d):
                    d[sx(e)] = e
            g = [d[k] for k in sorted(d)]
            if len(g) < 2:
                continue
            for level, spans in sl.beam_segments([sl.beam_count(e.duration_base) for e in g]).items():
                for i, j in spans:
                    if i != j or level < 2:
                        continue
                    e = g[i]
                    near = min(abs(sx(q) - sx(e)) for q in g if q is not e)
                    bms = list(getattr(e, "src_beams", None) or [])
                    if any(0.5 * il <= abs(b[2] - b[0]) < 0.7 * near for b in bms) or near < 1.2 * il:
                        continue
                    b = main
                    if abs(b[2] - b[0]) < 0.7 * near:
                        continue
                    k = (b[3] - b[1]) / (b[2] - b[0])
                    xs, best = sx(e), None
                    for sd in (-1, 1):
                        if (i == 0 and sd < 0) or (i == len(g) - 1 and sd > 0):
                            continue
                        xa = int(round(xs + sd * 0.3 * il))
                        yb = b[1] + k * (xa - b[0])
                        y0 = yb + (level - 1) * 0.72 * il * (1 if up else -1)
                        a0, a1 = int(max(0, y0 - 0.7 * il)), int(min(H, y0 + 0.7 * il))
                        if not 1 <= xa < W - 1 or a1 - a0 < il:
                            continue
                        rr = [(p + a0, q + a0) for p, q in _runs(gray[a0:a1, xa] < 140) if 0.25 * il <= q - p <= 0.75 * il
                              and abs((p + q) / 2.0 + a0 - y0) < 0.3 * il]
                        if len(rr) != 1:
                            continue
                        c = (rr[0][0] + rr[0][1] - 1) / 2.0
                        x = xa
                        while 0 < x + sd < W - 1 and abs(x - xs) < near:
                            y = c + k * (x + sd - xa)
                            v = gray[int(round(y - 0.12 * il)):int(round(y + 0.12 * il)) + 1, x + sd]
                            if not len(v) or (v < 140).mean() < 0.99:
                                break
                            x += sd
                        L = abs(x - xs)
                        if 0.5 * il <= L < 0.7 * near:
                            q = (sorted((xs, float(x))), c, xa, float(rr[0][1] - rr[0][0]), L)
                            best = q if best is None or L > best[4] else best
                    if best:
                        (x0, x1), c, xa, th, _L = best
                        e.src_beams = (bms or [main]) + [(float(x0), float(c + k * (x0 - xa)), float(x1), float(c + k * (x1 - xa)), th)]
                        n += 1
    return n


def close_lines(score, gray, staff_groups, barlines):
    """[v10.02] 줄의 마지막 마디선을 Audiveris가 놓쳐(이음줄 둘이 마디선에 닿음 — Let It Be 12마디) 끝이 열린 줄: 오선 오른쪽 끝의
    세로줄을 원본에서 찾아 넣는다. 음이 있는 마지막 마디만. 반환: 넣은 줄 수."""
    if not isinstance(barlines, dict):
        return 0
    H, W = gray.shape[:2]
    n = 0
    for sid, grp in (staff_groups or {}).items():
        ms = sorted((m for m in score.measures if m.system == sid), key=lambda m: m.number)
        b = getattr(ms[-1], "_src_bounds", None) if ms else None
        if not grp or not b or b[1] < 1e8:
            continue
        nx = [e.src_bbox[0] + (0.8 * e.src_bbox[2] if e.kind == "note" else 0.5 * e.src_bbox[2]) for e in ms[-1].elements
              if e.kind in ("note", "rest") and e.src_bbox]      # [v10.03] 마디선까지 넓게 잡힌 쉼표 상자가 있어도(I Have a Dream 17마디)
        if not nx:
            continue
        il = _il(grp[0])
        x0 = int(max(nx) + 0.15 * il)
        cols = np.ones(W - x0, bool)
        for ys in grp:
            cols &= (gray[int(ys[0]):int(ys[4]) + 1, x0:W] < 160).mean(axis=0) > 0.95
        r = _runs(cols)
        if len(r) != 1 or r[0][1] - r[0][0] > 0.35 * il:
            continue
        x = x0 + (r[0][0] + r[0][1] - 1) / 2.0
        rt = gray[int(grp[0][0]) - 1:int(grp[0][0]) + 2, int(x + 0.4 * il):int(min(W, x + 1.2 * il))] < 160
        if rt.size and rt.any(axis=0).mean() > 0.5:              # 오선이 더 이어진다 — 끝 마디선이 아니다
            continue
        barlines.setdefault(sid, []).append(float(x))
        barlines[sid].sort()
        ms[-1]._src_bounds = (b[0], float(x)) + tuple(b[2:])
        n += 1
    return n


def drop_text_rests(score, staff_groups):
    """[v10.02] 코드 이름의 '7'을 8분쉼표로 읽은 것(Seasons of Love 8마디 'Gm7'): 오선 밖에 한 칸 넘게 떨어져 있고 보통 쉼표(1.9칸)보다
    뚜렷이 작은 8·16분쉼표를 지운다. 반환: 마디 번호들."""
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            if e.kind != "rest" or e.duration_base not in (4, 8, 16) or not e.src_bbox or e.staff_no - 1 >= len(grp) or getattr(e, "synthetic", False):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            y, h = e.src_bbox[1] + e.src_bbox[3] / 2.0, e.src_bbox[3]
            if h < (1.9 if e.duration_base == 4 else 1.55) * il and max(ys[0] - y, y - ys[4]) > 1.2 * il:
                m.elements.remove(e)
                mate = min((q for q in m.elements if q.staff_no == e.staff_no and q.src_bbox), key=lambda q: abs(q.src_bbox[0] - e.src_bbox[0]), default=None)
                if mate is not None:                          # 그 쉼표에 걸려 있던 쐐기·셈여림은 옆 음으로 옮긴다(봄이 오면 22마디)
                    for hp in getattr(score, "hairpins", None) or []:
                        hp.start = mate if hp.start is e else hp.start
                        hp.stop = mate if hp.stop is e else hp.stop
                    if getattr(e, "dynamic", None) and not getattr(mate, "dynamic", None):
                        mate.dynamic = e.dynamic
                out.append(m.number)
    return out


def drop_pale_heads(score, gray):
    """[v10.02] 악보 위에 옅은 색으로 덧그린 화살표 촉 등을 음표 머리로 읽은 것(오 샹젤리제 16마디): 다른 머리는 모두 새까만데 혼자 옅은
    회색이고 기둥도 없는 머리를 지운다. 반환: 마디 번호들."""
    def tone(e):
        x, y, w, h = (int(v) for v in e.src_bbox)
        r = gray[y + h // 3:y + h - h // 3, x + w // 3:x + w - w // 3]
        return float(np.median(r)) if r.size else None
    al = [(m, e, tone(e)) for m in score.measures for e in m.elements if e.kind == "note" and e.src_bbox and e.duration_base >= 4]
    al = [t for t in al if t[2] is not None]
    if len(al) < 12:
        return []
    med = float(np.median([t[2] for t in al]))
    out = []
    for m, e, v in al:
        if v > med + 45 and v < 200 and not getattr(e, "src_stem", None):
            m.elements.remove(e)
            score.arcs[:] = [a for a in score.arcs if a.start is not e and a.stop is not e]
            out.append(m.number)
    return out


def slash_line(gray, ys, c, t, cx, cy, h):
    """꾸밈음 기둥(가로 c, 위 끝 t)을 지나는 빗금의 두 끝점(머리 가운데에서 잰 거리) 또는 None."""
    H, W = gray.shape[:2]
    il = _il(ys)
    lines = list(ys) + [ys[0] - k * il for k in (1, 2, 3)] + [ys[4] + k * il for k in (1, 2, 3)]

    def at(xx):
        """기둥 왼쪽 한 열의 가는 잉크 가운데들(오선·덧줄 자리는 뺀다)"""
        r = _runs(gray[t:int(cy - 0.5 * h), xx] < 170)
        return [(p + q - 1) / 2.0 + t for p, q in r if q - p <= 0.35 * il
                and (q - p > 0.16 * il or min(abs((p + q - 1) / 2.0 + t - l) for l in lines) > 0.13 * il)]
    pts = []
    for xx in range(int(c - 0.12 * il) - 1, int(max(0, c - 0.9 * il)), -1):
        q = at(xx)
        if pts:
            q = [v for v in q if -0.05 * il <= v - pts[-1][1] <= 0.25 * il]
        if not q:
            if pts or xx < c - 0.35 * il:
                break
            continue
        pts.append((xx, min(q, key=lambda v: abs(v - (pts[-1][1] if pts else v)))))
    if len(pts) >= 3 and pts[-1][1] - pts[0][1] > 0.02 * il:
        px, py = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
        k_, b_ = np.polyfit(px, py, 1)
        if -1.6 <= k_ <= -0.25:
            x0, x1 = float(px.min()), c + 0.1 * il
            while x1 < min(W - 1, c + 1.4 * il):          # 오른쪽 끝까지
                yy = int(round(k_ * x1 + b_))
                if yy < 1 or not (gray[yy - 1:yy + 2, int(x1)] < 170).any():
                    break
                x1 += 1
            return tuple(float(v) for v in (x0 - cx, k_ * x0 + b_ - cy, x1 - cx, k_ * x1 + b_ - cy))
    return None


def measure_grace(score, gray, staff_groups):
    """꼬리 달린 홑 꾸밈음의 기둥 끝(src_stem)과 빗금 자리(grace_slash: 머리 가운데에서 잰 두 끝점). 반환: 잰 수."""
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or not e.is_grace or not e.src_bbox or getattr(e, "src_stem", None) or e.staff_no - 1 >= len(grp) \
                    or e.beam_group not in (-1, None) or e.chord_group not in (-1, None):
                continue
            il = _il(grp[e.staff_no - 1])
            x, y, w, h = e.src_bbox
            cx, cy = x + w / 2.0, y + h / 2.0
            if not 0.4 * il <= w <= 1.1 * il:
                continue
            best = None
            for c in range(int(x + 0.6 * w), int(x + w + 0.15 * il) + 1):      # 위로 뻗은 기둥(꾸밈음은 늘 위로 그린다)
                if not 1 <= c < W - 1:
                    continue
                t = int(cy - 0.3 * h)
                while t > 0 and (gray[t - 1, c - 1:c + 2] < 150).any() and gray[t - 1, c] < 200:
                    t -= 1
                if best is None or t < best[0]:
                    best = (t, c)
            if best is None or not 1.4 * il <= cy - best[0] <= 4.2 * il:
                continue
            t, c = best
            # 기둥 왼쪽은 비어 있어야 한다(빗금·오선 말고)
            lf = (gray[t:int(cy - 0.6 * h), max(0, int(c - 0.45 * il)):max(1, int(c - 0.15 * il))] < 140)
            if lf.size and lf.mean() > 0.3:
                continue
            e.src_stem = (float(c), float(t), float(cy + 0.2 * h))
            n += 1
            if getattr(e, "grace_plain", False):
                continue
            sl = slash_line(gray, grp[e.staff_no - 1], c, t, cx, cy, h)
            if sl:
                e.grace_slash = sl
    return n


def paren_breaths(score, gray, staff_groups):
    """괄호로 싼 숨표 '(,)' (구름 2·10·18·26마디): 숨표 양옆의 괄호를 원본 윤곽대로 함께 그린다. 반환: 마디 번호들."""
    from .source_extras import _outline, _no_staff
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            hx, hy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
            arts = list(e.articulations or [])
            for a in [q for q in arts if q.get("kind") == "breath" and q.get("dx") is not None]:
                bx, by = hx + a["dx"], hy + a["dy"]
                x0, x1, y0, y1 = int(max(0, bx - 1.6 * il)), int(min(W, bx + 1.6 * il)), int(max(0, by - 1.3 * il)), int(min(H, by + 1.3 * il))
                raw = _no_staff((gray[y0:y1, x0:x1] < 140).astype(np.uint8), grp[e.staff_no - 1], y0, il)
                k, lab, st, _c = cv2.connectedComponentsWithStats(raw, connectivity=8)
                side = {}
                for j in range(1, k):
                    x, y, w, h, ar = (int(v) for v in st[j])
                    if not (0.1 * il <= w <= 0.55 * il and 0.9 * il <= h <= 1.9 * il and h >= 2.4 * w) or abs(y + y0 + h / 2.0 - by) > 0.4 * il \
                            or min(x, y, raw.shape[1] - x - w, raw.shape[0] - y - h) <= 0:
                        continue
                    c = lab[y:y + h, x:x + w] == j
                    ctr = [np.nonzero(r)[0].mean() for r in c]
                    bow = (ctr[0] + ctr[-1]) / 2.0 - ctr[h // 2]                # '(' 는 가운데가 왼쪽으로 부른다
                    s = -1 if x + w / 2.0 + x0 < bx else 1
                    if (bow > 0.06 * il) if s < 0 else (bow < -0.06 * il):
                        side[s] = j
                if len(side) != 2:
                    continue
                js = list(side.values())
                xa, ya = min(int(st[j][0]) for j in js), min(int(st[j][1]) for j in js)
                xb, yb = max(int(st[j][0] + st[j][2]) for j in js), max(int(st[j][1] + st[j][3]) for j in js)
                poly = _outline(raw.copy(), np.isin(lab, js), x0 - hx, y0 - hy)
                gx, gy = (xa + xb) / 2.0 + x0 - hx, (ya + yb) / 2.0 + y0 - hy
                if poly and not any(q.get("kind") == "orn_shape" and abs(q["dx"] - gx) < 0.5 * il and abs(q["dy"] - gy) < 0.5 * il for q in arts):
                    e.articulations = list(e.articulations) + [{"kind": "orn_shape", "above": True, "dx": gx, "dy": gy, "poly": poly, "w": float(xb - xa)}]
                    out.append(m.number)
    return sorted(set(out))


def fermatas_below(score, gray, staff_groups):
    """보표 아래에 뒤집혀 찍힌 늘임표(음악사 18마디: 아래 성부) — 아래로 부른 활 위에 점. 가사로 보고 지나쳤다. 반환: 마디 번호들."""
    from . import brush
    H, W = gray.shape[:2]
    tops = sorted(ys[0] for grp in (staff_groups or {}).values() for ys in grp)
    out = []
    for sid, grp in (staff_groups or {}).items():
        ms = [m for m in score.measures if m.system == sid]
        for ys in grp:
            il = _il(ys)
            nxt = min((t for t in tops if t > ys[4]), default=H)
            ya, yb = int(ys[4] + 0.2 * il), int(min(H, ys[4] + 7.5 * il, nxt - 1.5 * il))
            if yb - ya < 2 * il:
                continue
            k, lab, st, _c = cv2.connectedComponentsWithStats((gray[ya:yb] < 140).astype(np.uint8), connectivity=8)
            for j in range(1, k):
                x, y, w, h, ar = (int(v) for v in st[j])
                if not (1.7 * il <= w <= 3.1 * il and 0.8 * il <= h <= 1.8 * il) or y == 0 or y + h >= yb - ya or ar > 0.62 * w * h:
                    continue
                dots = [q for q in range(1, k) if q != j and x < st[q][0] and st[q][0] + st[q][2] < x + w and 0.25 * il <= st[q][2] <= 0.8 * il
                        and 0.25 * il <= st[q][3] <= 0.8 * il and st[q][1] + st[q][3] < y + h and st[q][1] > y - 0.3 * il]
                if len(dots) != 1 or abs(st[dots[0]][0] + st[dots[0]][2] / 2.0 - x - w / 2.0) > 0.2 * il:
                    continue
                c = np.isin(lab[y:y + h, x:x + w], (j, dots[0]))
                sc = 0.0
                for f in np.arange(0.75, 1.35, 0.05):
                    t = brush._template("\uE4C1", 4 * il * float(f))
                    if t is not None and 0.85 <= t.shape[0] / float(h) <= 1.18 and 0.85 <= t.shape[1] / float(w) <= 1.18:
                        sc = max(sc, float(brush._iou_centered(c, t)))
                if sc < 0.62:
                    continue
                cx, cy = x + w / 2.0, ya + y + h / 2.0
                m = next((q for q in ms if getattr(q, "_src_bounds", None) and q._src_bounds[0] <= cx < q._src_bounds[1]), None)
                if m is None or any(v.get("kind") == "bar_fermata" and abs(v["x"] - cx) < il and abs(v["y"] - cy) < il for v in (getattr(m, "nav", None) or [])):
                    continue
                m.nav = list(getattr(m, "nav", None) or []) + [{"kind": "bar_fermata", "x": float(cx), "y": float(cy), "h": float(h), "text": "below", "symbol_only": True}]
                out.append(m.number)
    return out


def legend_lines(score, gray, staff_groups):
    """첫 보표 위에 따로 찍힌 한 줄 장단 악보(신고산타령 '자진타령장단'의 구음 줄): 노래의 일부가 아니라 안내 그림이므로 원본 윤곽 그대로
    보여 주고, 그 쉼표를 첫 마디의 쉼표로 읽은 것은 지운다. 반환: 찾은 수."""
    if not score.measures or not staff_groups:
        return 0
    m1 = min(score.measures, key=lambda q: q.number)
    grp = staff_groups.get(m1.system) or []
    if not grp:
        return 0
    il = _il(grp[0])
    yb = int(grp[0][0] - 2.5 * il)
    if yb < 3 * il:
        return 0
    ink = (gray[:yb] < 170).astype(np.uint8)
    ln = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(5 * il)), np.uint8))
    ln = cv2.morphologyEx(ln, cv2.MORPH_CLOSE, np.ones((3, int(3 * il)), np.uint8))
    k, _lab, st, _c = cv2.connectedComponentsWithStats(ln, connectivity=8)
    rows = [tuple(int(v) for v in st[j]) for j in range(1, k) if st[j][2] >= 12 * il and st[j][3] <= 0.35 * il]
    n = 0
    for x, y, w, h, _a in rows:
        yl = y + h / 2.0
        if any(q[1] != y and abs(q[1] - y) < 3.2 * il and min(q[0] + q[2], x + w) - max(q[0], x) > 0.3 * w for q in rows):
            continue                                       # 오선·표
        ya, y2 = int(max(0, yl - 3.6 * il)), int(min(yb, yl + 3.0 * il))
        xa, xb = int(max(0, x - 0.4 * il)), int(min(gray.shape[1], x + w + 0.4 * il))
        reg = (gray[ya:y2, xa:xb] < 140).astype(np.uint8)
        body = reg.copy()
        body[max(0, y - ya - 1):y + h - ya + 1] = 0
        # 줄에 걸린 음표 머리(가운데가 줄 위아래 0.7칸 안, 속이 찬 타원) 셋 이상일 때만 장단 줄로 본다
        op = cv2.morphologyEx(reg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.55 * il)),) * 2))
        k2, _l2, s2, c2 = cv2.connectedComponentsWithStats(op, connectivity=8)
        heads = [j for j in range(1, k2) if abs(c2[j][1] + ya - yl) < 0.9 * il and 0.5 * il <= s2[j][2] <= 1.6 * il]
        if len(heads) < 3:
            continue
        k3, l3, s3, c3 = cv2.connectedComponentsWithStats(reg, connectivity=8)
        keep = [j for j in range(1, k3) if s3[j][0] > 0 and s3[j][0] + s3[j][2] < reg.shape[1] and s3[j][1] > 0
                and s3[j][1] + s3[j][3] < reg.shape[0]]
        if not keep:
            continue
        mask = np.isin(l3, keep).astype(np.uint8)
        cs, _h = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        # 속이 빈 곳은 '빈 칸' 쪽의 윤곽으로 잰다(잉크 쪽 윤곽을 희게 칠하면 가는 기둥까지 지워진다)
        k4, l4, s4, _c4 = cv2.connectedComponentsWithStats(cv2.copyMakeBorder(1 - mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1), connectivity=4)
        out_ = l4[0, 0]
        hs = [q for j in range(1, k4) if j != out_ and s4[j][4] >= 4
              for q in cv2.findContours((l4[1:-1, 1:-1] == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]
        cx, cy = xa + reg.shape[1] / 2.0, float(yl)
        polys = [([(float(p[0][0] + xa - cx), float(p[0][1] + ya - cy)) for p in c], hole)
                 for c, hole in [(c, False) for c in cs] + [(c, True) for c in hs] if len(c) >= 3]
        if any(v.get("kind") == "ink" and abs(v["y"] - cy) < il for v in (getattr(m1, "nav", None) or [])):
            continue
        for m in score.measures:
            for e in [q for q in m.elements if q.kind == "rest" and q.src_bbox and ya <= q.src_bbox[1] + q.src_bbox[3] / 2.0 <= y2
                      and xa <= q.src_bbox[0] <= xb]:
                m.elements.remove(e)
        m1.nav = list(getattr(m1, "nav", None) or []) + [{"kind": "ink", "x": float(cx), "y": cy, "ink": polys, "symbol_only": True}]
        n += 1
    return n


def gugak_time_note(score, gray, staff_groups):
    """국악식 박자표 아래 음표(16 / ♩.)의 머리와 점 자리 → header_x[줄][보표]["g_head"/"g_dot"]. 반환: 잰 수."""
    ts = str(getattr(score, "ts_symbol", "") or "")
    if not ts.startswith("gugak:") or not score.measures:
        return 0
    m1 = min(score.measures, key=lambda q: q.number)
    n = 0
    for sn, ys in enumerate((staff_groups or {}).get(m1.system) or [], 1):
        d = ((getattr(score, "header_x", None) or {}).get(m1.system) or {}).get(sn)
        if not d or d.get("time") is None:
            continue
        il = _il(ys)
        fx = min([e.src_bbox[0] for e in m1.elements if e.src_bbox and e.staff_no == sn] or [1e9])
        x0, x1 = int(max(0, d["time"] - 1.6 * il)), int(min(fx - 0.15 * il, d["time"] + 2.2 * il, gray.shape[1]))
        y0, y1 = int(round(ys[2] + 0.12 * il)), int(round(ys[3] - 0.1 * il))
        if x1 - x0 < il or y1 - y0 < 3:
            continue
        cols = (gray[y0:y1, x0:x1] < 140).mean(axis=0) > 0.3
        rr = [(p + x0, q + x0) for p, q in _runs(cols)]
        hd = [r for r in rr if 0.8 * il <= r[1] - r[0] <= 1.6 * il]
        if len(hd) != 1:
            continue
        d["g_head"] = (hd[0][0] + hd[0][1] - 1) / 2.0
        # [v10.1] 위 숫자의 가로 가운데(강원도아리랑 '10': 0.2칸 왼쪽)
        yn = [int(round(ys[0] + k * il)) for k in (0.25, 0.8, 1.2, 1.75)]
        nx = np.nonzero(((gray[yn[0]:yn[1], x0:x1] < 140).any(axis=0)) | ((gray[yn[2]:yn[3], x0:x1] < 140).any(axis=0)))[0]
        if len(nx) and 0.8 * il <= nx[-1] - nx[0] <= 3.4 * il and nx[0] > 0 and nx[-1] < x1 - x0 - 1 \
                and abs((nx[0] + nx[-1]) / 2.0 + x0 - d["time"]) < 0.5 * il:
            d["g_num"] = float((nx[0] + nx[-1]) / 2.0 + x0)
        dt = [r for r in rr if 0.15 * il <= r[1] - r[0] <= 0.6 * il and 0.05 * il <= r[0] - hd[0][1] <= 1.2 * il]
        if ts.endswith(":1") and len(dt) == 1:
            d["g_dot"] = (dt[0][0] + dt[0][1] - 1) / 2.0
        n += 1
    return n


def snap_heads(score, gray, staff_groups):
    """머리 상자가 제 기둥에서 떨어져 읽힌 음(음악사 72마디 끝 음: 왼쪽으로 0.2칸)을 기둥에 맞춘다 — 같은 방향 음들의 '기둥–머리' 거리가
    기준이고, 옮긴 자리에 머리 잉크가 더 잘 찰 때만. 반환: 옮긴 수."""
    H, W = gray.shape[:2]
    rows = {True: [], False: []}
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            st = getattr(e, "src_stem", None)
            if e.kind != "note" or e.is_grace or getattr(e, "cue", None) or getattr(e, "head", "") or not st or not e.src_bbox \
                    or e.staff_no - 1 >= len(grp) or e.duration_base < 4 or e.chord_group not in (-1, None):
                continue
            x, y, w, h = e.src_bbox
            up = y + h / 2.0 > (st[1] + st[2]) / 2.0
            rows[up].append((e, x + w / 2.0 - st[0], _il(grp[e.staff_no - 1])))
    n = 0
    for up, v in rows.items():
        if len(v) < 6:
            continue
        med = float(np.median([d / il for _e, d, il in v]))
        for e, d, il in v:
            off = med * il - d
            if not 0.14 * il <= abs(off) <= 0.45 * il:
                continue
            x, y, w, h = e.src_bbox
            cy, rx, ry = y + h / 2.0, 0.5 * w, 0.36 * h

            def fill(cx):
                ya, yb, xa, xb = int(cy - ry), int(cy + ry) + 1, int(cx - rx), int(cx + rx) + 1
                if ya < 0 or xa < 0 or yb > H or xb > W:
                    return 0.0
                g = gray[ya:yb, xa:xb] < 140
                yy, xx = np.mgrid[ya:yb, xa:xb]
                k = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 0.9
                return float(g[k].mean()) if k.any() else 0.0
            a, b = fill(x + w / 2.0), fill(x + w / 2.0 + off)
            if b >= 0.93 and b > a + 0.04:
                e.src_bbox = (int(round(x + off)), y, w, h)      # (src_x는 그대로 — 바꾸면 '편집한 음'으로 본다)
                n += 1
    return n


def stale_x(score, gray, staff_groups):
    """화음에 나중에 넣은 머리의 src_x가 옆 머리 자리로 남아 머리 상자와 한 머리 넘게 다른 것(음악사 18마디 마름모 화음: 기둥째
    왼쪽에 그림)을 상자에 맞춘다. 반환: 고친 수."""
    n = 0
    for m in score.measures:
        for e in m.elements:
            if e.kind != "note" or e.is_grace or not e.src_bbox or not e.src_bbox[2] or e.src_x is None or e.chord_group in (-1, None) \
                    or getattr(e, "synthetic", False) or getattr(e, "disp_x", None) is not None:
                continue
            x, _y, w, _h = e.src_bbox
            mates = [q for q in m.elements if q is not e and q.chord_group == e.chord_group and q.staff_no == e.staff_no and q.src_bbox]
            if not w < abs(x + w / 2.0 - e.src_x) < 3 * w or not any(abs(q.src_bbox[0] - x) < 0.3 * w for q in mates):
                continue
            o = getattr(e, "_orig", None)
            same = o is not None and o == (e.step, e.octave, e.duration_base, e.src_x)
            e.src_x = x
            if same:
                e._orig = (e.step, e.octave, e.duration_base, e.src_x)
            n += 1
    return n


def stems_in_text(score, gray, staff_groups):
    """기둥 끝이 바로 위 코드 글자까지 이어져 길게 잰 것(성가 275번 3마디: A♭의 A와 맞닿음)을 글자 아래에서 끊는다. 반환: 고친 수."""
    from . import brush

    def flag(x, y, il):
        """기둥 끝이 (x, y)일 때 8분 꼬리 자리에 원본 잉크가 찬 비율"""
        t = brush._template("\uE240", 4 * il)
        g = gray[int(max(0, y)):int(max(0, y)) + t.shape[0], int(x):int(x) + t.shape[1]] < 140 if t is not None else np.zeros((0, 0), bool)
        return float(g[np.asarray(t) > 0].mean()) if t is not None and g.shape == t.shape[:2] else 0.0
    n = 0
    box = [(h["x"] - h["bw"] / 2.0, h["y"] - h["bh"] / 2.0, h["x"] + h["bw"] / 2.0, h["y"] + h["bh"] / 2.0) for m in score.measures
           for e in m.elements for h in [getattr(e, "harmony", None)] if h and h.get("x") is not None and h.get("y") is not None and h.get("bw") and h.get("bh")]
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            st = getattr(e, "src_stem", None)
            if e.kind != "note" or e.is_grace or not st or not e.src_bbox or e.duration_base != 8 or e.beam_group not in (-1, None) \
                    or e.staff_no - 1 >= len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            hy = e.src_bbox[1] + e.src_bbox[3] / 2.0
            for x0, y0, x1, y1 in box:
                if x0 <= st[0] <= x1 and y0 - 0.2 * il <= st[1] < y1 - 0.25 * il and hy - y1 >= 2.0 * il:
                    # [v10.1] 꼬리가 가장 잘 덮이는 끝을 찾는다. 정말 글자와 겹쳐 찍힌 꼬리(성가 57·310번)는 그대로
                    v, t = max((flag(st[0], q, il), -q) for q in range(int(st[1]), int(min(y1 + 0.6 * il, hy - 2.0 * il)) + 1))
                    if v >= 0.5 and v > flag(st[0], st[1], il) + 0.09:      # (꼬리가 가는 글꼴은 0.5쯤)
                        e.src_stem = (st[0], float(-t), st[2])
                        n += 1
                    break
    return n


def late_tuplets(score, gray, staff_groups):
    """음의 차례를 바로잡은 뒤에 셋잇단 숫자 자리를 다시 잰다(음악사 118마디: 되살린 음이 맨 뒤에 있어 묶음이 어긋나 못 쟀다)."""
    from . import ink_check as ik
    return ik.measure_tuplet_pos(score, gray, staff_groups, missing=True)


def _breath_graces(score, gray, staff_groups):
    return drop_breath_graces(score, staff_groups)


def run(score, gray, staff_groups):
    """모두 차례로. 하나가 틀어져도 나머지는 한다. 반환: 알림 문구들."""
    notes = []
    for f in (snap_heads, stale_x, stems_in_text, late_tuplets, measure_hooks, measure_grace, paren_breaths, fermatas_below, fermata_sizes, _breath_graces, legend_lines, gugak_time_note):
        try:
            r = f(score, gray, staff_groups)
            if f is paren_breaths and r:
                notes.append("괄호로 싼 숨표의 괄호를 원본 모양대로 넣었습니다: " + ", ".join(f"{q}마디" for q in r))
            if f is fermatas_below and r:
                notes.append("보표 아래의 늘임표를 넣었습니다: " + ", ".join(f"{q}마디" for q in sorted(set(r))))
        except Exception:
            import traceback
            traceback.print_exc()
    return notes


def fill_triplet(score, blobs, gray, staff_groups):
    """[v10.02] 한 박이 모자란 마디에 못 읽은 검은 머리 셋이 나란하고 그 위나 아래에 '3'이 찍혀 있으면 셋잇단음표로 넣는다
    (지금 이 순간 26마디: 코다 뒤 음자리표를 2분음표로 읽느라 Audiveris가 뒤의 셋잇단을 버렸다). 반환: 마디 번호들."""
    from score.model import Element, _alter_map
    from .ink_check import _ink_stem_probe, _flag_strokes, _DIA_TOP, _STEP
    from . import brush
    from score import editing as ed
    clefs = getattr(score, "staff_clefs", None) or {}
    H, W = gray.shape[:2]
    out = []
    v = ed.validate(score)
    for m in score.measures:
        st = v.get(m.number)
        grp = (staff_groups or {}).get(m.system) or []
        es = [e for e in m.elements if not e.is_grace]
        if not st or st[0] != "under" or not es or len({e.staff_no for e in es}) != 1 or any(e.chord_group not in (-1, None) for e in es):
            continue
        if abs(st[2] - sum(e.quarter_length() for e in es) - 1.0) > 0.02:      # (한 줄로 이어지는 음이 두 성부로 나뉘어 있어도 모두 더해 본다)
            continue
        sn = m.elements[0].staff_no
        if sn - 1 >= len(grp):
            continue
        ys = grp[sn - 1]
        il = _il(ys)
        hb = sorted((b for b in blobs or [] if b.get("kind") == "head" and b.get("measure") == m.number and b.get("staff_no", sn) == sn
                     and not b.get("hollow")), key=lambda b: b["box"][0])
        if len(hb) != 3:
            continue
        x0, x1 = hb[0]["box"][0], hb[2]["box"][2]
        if x1 - x0 > 9 * il or any(e.src_bbox and x0 - 0.3 * il < e.src_bbox[0] + e.src_bbox[2] / 2.0 < x1 + 0.3 * il for e in m.elements):
            continue
        ok = False
        for ya, yb in ((min(b["box"][1] for b in hb) - 6.5 * il, min(b["box"][1] for b in hb) - 0.5 * il),
                       (max(b["box"][3] for b in hb) + 0.5 * il, max(b["box"][3] for b in hb) + 6.0 * il)):
            r = gray[int(max(0, ya)):int(min(H, yb)), int(x0):int(x1 + 0.8 * il)] < 140
            t = brush.find_tuplet3(r, il) if r.size else None
            ok = ok or bool(t and t[0] >= 0.72)
        pr = [_ink_stem_probe(gray, (b["box"][0], b["box"][1], b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]), il, sn) for b in hb]
        if not ok or any(p is None for p in pr):
            continue
        cl = clefs.get(m.system) or []
        clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
        vo = es[0].voice_no
        for e in es:
            e.voice_no = vo
        for b, p in zip(hb, pr):
            a0, b0, a1, b1 = b["box"]
            dia = _DIA_TOP.get(clef, 38) - int(round(((b0 + b1) / 2.0 - ys[0]) / (il / 2.0)))
            e = Element(kind="note", duration_base=8, dotted=False, step=_STEP[dia % 7], octave=dia // 7,
                        alter=_alter_map(score.key_at(m.number)).get(_STEP[dia % 7], 0), src_bbox=(int(a0), int(b0), int(a1 - a0), int(b1 - b0)),
                        src_x=int(a0), staff_no=sn, voice_no=vo, synthetic=True, in_triplet=True)
            e.tup_actual, e.tup_normal, e.auto_added = 3, 2, True
            e.src_stem, e.stem_dir_img = p.src_stem, p.stem_dir_img
            m.elements.append(e)
            b["kind"] = "done"
        m.unexplained_heads = {k: q for k, q in (getattr(m, "unexplained_heads", None) or {}).items() if k != sn}
        m.elements.sort(key=lambda e: (e.src_x or 0))
        out.append(m.number)
    return out


def trim_flagged_quarters(score, gray, staff_groups):
    """[v10.02] 꼬리를 못 읽어 4분음표로 적힌 8분·16분음표(너에게 25마디: 16분 셋을 4분 셋으로 읽어 마디가 넘치니 뒤의 네 음을 버렸다) —
    넘치거나 꽉 찬 마디에서 원본에 꼬리가 또렷한 4분음표를 꼬리 수대로 줄인다. 반환: 마디 번호들."""
    from .ink_check import _flag_strokes, _beam_at_stem
    from score import editing as ed
    out = []
    v = ed.validate(score)
    for m in score.measures:
        st = v.get(m.number)
        grp = (staff_groups or {}).get(m.system) or []
        if not st or st[0] != "over":
            continue
        ch = []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or e.duration_base != 4 or e.dotted or e.in_triplet or not getattr(e, "src_stem", None) or not e.src_bbox \
                    or e.beam_group not in (-1, None) or e.staff_no - 1 >= len(grp) or e.chord_group not in (-1, None):
                continue
            il = _il(grp[e.staff_no - 1])
            k = _flag_strokes(gray, e, il) or 0
            if 1 <= k <= 2 and not _beam_at_stem(gray, e, il):
                ch.append((e, 4 * 2 ** k))
        if len(ch) < 2 and len({e.voice_no for e in m.elements}) < 2:      # 한 성부에 한 음뿐이면 다른 단계가 맡는다
            continue
        for e, b in ch:
            e.duration_base = b
        out.append(m.number)
    return out


def complete_stem_chords(score, gray, staff_groups):
    """[v10.03] 한 기둥에 걸린 검은 머리 가운데 빠진 것을 채운다(영웅 2마디: 세 음 화음에서 맨 아래 하나만 읽음) — 이미 읽은 음의 기둥을 따라
    같은 쪽, 오선 자리마다 머리 타원이 꽉 차고 그 바깥이 비어 있을 때만. 반환: 마디 번호들."""
    from score.model import Element, _alter_map
    from .ink_check import _DIA_TOP, _STEP
    clefs = getattr(score, "staff_clefs", None) or {}
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            st = getattr(e, "src_stem", None)
            if e.kind != "note" or e.is_grace or getattr(e, "cue", None) or getattr(e, "head", "") or e.duration_base < 4 or not st or not e.src_bbox \
                    or e.staff_no - 1 >= len(grp) or not e.src_bbox[2]:
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            x, y, w, h = e.src_bbox
            if not 1.05 * il <= w <= 1.6 * il:
                continue
            cx, cy = x + w / 2.0, y + h / 2.0
            up = cy > (st[1] + st[2]) / 2.0
            mates = [q for q in m.elements if q is e or (e.chord_group not in (-1, None) and q.chord_group == e.chord_group and q.staff_no == e.staff_no)]
            if any(abs(q.src_bbox[0] - x) > 0.4 * w for q in mates if q.src_bbox):
                continue                                     # 2도로 비킨 화음은 손대지 않는다
            near = [q for q in m.elements if q.kind == "note" and q.staff_no == e.staff_no and q.src_bbox and abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - cx) < 1.4 * w]
            here = [int(round((q.src_bbox[1] + q.src_bbox[3] / 2.0 - ys[0]) / (il / 2.0))) for q in near]
            lo, hi = (st[1] + 1.6 * il, st[2] + 0.2 * il) if up else (st[1] - 0.2 * il, st[2] - 1.6 * il)
            new = []
            for p in range(int(np.ceil((lo - ys[0]) / (il / 2.0))), int(np.floor((hi - ys[0]) / (il / 2.0))) + 1):
                if any(abs(p - q) < 2 for q in here + new) or not -8 <= p <= 16:
                    continue
                c = ys[0] + p * il / 2.0
                rx, ry = 0.46 * w, 0.34 * h
                y0, y1, x0, x1 = int(c - 0.5 * h), int(c + 0.5 * h) + 1, int(cx - 0.95 * w), int(cx + 0.95 * w) + 1
                if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
                    continue
                g = gray[y0:y1, x0:x1] < 140
                yy, xx = np.mgrid[y0:y1, x0:x1]
                t = -0.42                                     # 머리는 오른쪽 위로 기울어 있다
                u, v = (xx - cx) * np.cos(t) + (yy - c) * np.sin(t), -(xx - cx) * np.sin(t) + (yy - c) * np.cos(t)
                inn = (u / rx) ** 2 + (v / ry) ** 2 <= 0.95
                far = (np.abs(xx - cx) > 0.62 * w) & (np.abs((yy - ys[0]) / il - np.round((yy - ys[0]) / il)) * il > 0.16 * il)
                if g[inn].mean() >= 0.97 and (not far.any() or g[far].mean() < 0.2):
                    new.append(p)
            if not new:
                continue
            cl = clefs.get(m.system) or []
            clef = cl[e.staff_no - 1] if e.staff_no - 1 < len(cl) else ("F" if e.staff_no >= 2 else "G")
            if e.chord_group in (-1, None):
                e.chord_group = max([q.chord_group for mm in score.measures for q in mm.elements if q.chord_group is not None] + [0]) + 1
            for p in new:
                dia = _DIA_TOP.get(clef, 38) - p
                n = Element(kind="note", duration_base=e.duration_base, dotted=False, step=_STEP[dia % 7], octave=dia // 7,
                            alter=_alter_map(score.key_at(m.number)).get(_STEP[dia % 7], 0),
                            src_bbox=(int(x), int(ys[0] + p * il / 2.0 - h / 2.0), int(w), int(h)), src_x=e.src_x, staff_no=e.staff_no,
                            voice_no=e.voice_no, synthetic=True)
                n.dotted, n.chord_group, n.auto_added, n.src_stem, n.beam_group = e.dotted, e.chord_group, True, st, e.beam_group
                n.in_triplet, n.tup_actual, n.tup_normal, n.stem_dir_img = e.in_triplet, e.tup_actual, e.tup_normal, getattr(e, "stem_dir_img", None)
                m.elements.append(n)
            out.append(m.number)
    return sorted(set(out))


def voices_by_stem(score, staff_groups=None):
    """[v10.03] 위아래 두 성부가 셋으로 갈라져 박이 맞지 않는 마디(어이얼어자리 7마디): 위로 선 음들과 아래로 선 음들이 저마다 마디를 꼭 채우면
    기둥 방향대로 두 성부로 다시 나눈다. 반환: 마디 번호들."""
    from score import editing as ed
    out = []
    v = ed.validate(score)
    for m in score.measures:
        st = v.get(m.number)
        if not st or st[0] not in ("over", "under"):
            continue
        for sn in {e.staff_no for e in m.elements}:
            es = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if len({e.voice_no for e in es}) < 2 or any(e.kind != "note" or not getattr(e, "src_stem", None) or not e.src_bbox for e in es):
                continue
            up = [e for e in es if e.src_bbox[1] + e.src_bbox[3] / 2.0 > (e.src_stem[1] + e.src_stem[2]) / 2.0]
            dn = [e for e in es if e not in up]

            def tot(al):
                seen, t = set(), 0.0
                for e in al:
                    if e.chord_group not in (-1, None):
                        if e.chord_group in seen:
                            continue
                        seen.add(e.chord_group)
                    t += e.quarter_length()
                return t
            if up and dn and abs(tot(dn) - st[2]) + abs(tot(up) - st[2]) > 0.01:
                # 두 성부가 같은 자리·같은 길이인데 한쪽만 점음표면 점을 놓친 것이다
                for a in up + dn:
                    b = next((q for q in (dn if a in up else up) if abs(q.src_bbox[0] - a.src_bbox[0]) < 0.4 * a.src_bbox[2]
                              and q.duration_base == a.duration_base and q.dotted and not a.dotted), None)
                    if b is not None and abs(tot(up if a in up else dn) + 2.0 / a.duration_base - st[2]) < 0.01:
                        a.dotted = True
                        if getattr(b, "dot_dx", None) is not None:      # 점은 짝의 점과 세로로 나란하다
                            a.dot_dx = b.dot_dx + (b.src_bbox[0] + b.src_bbox[2] / 2.0) - (a.src_bbox[0] + a.src_bbox[2] / 2.0)
            if up and dn and abs(tot(up) - st[2]) < 0.01 and abs(tot(dn) - st[2]) < 0.01:
                for e in up:
                    e.voice_no = 1
                for e in dn:
                    e.voice_no = 2
                out.append(m.number)
    return out


def fix_stem_barlines(score, gray, staff_groups, barlines, blobs):
    """[v10.03] 오선을 거의 다 지나는 음표 기둥을 마디선으로 읽은 것(그대를 사랑해 39마디: 진짜 마디선은 한 칸 반 오른쪽) → 진짜 마디선으로 옮기고
    그 사이의 음과 잉크를 앞 마디로 보낸다. 반환: 고친 수."""
    if not isinstance(barlines, dict):
        return 0
    n = 0
    W = gray.shape[1]
    for sid, grp in (staff_groups or {}).items():
        ms = sorted((m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)), key=lambda m: m.number)
        if not grp:
            continue
        il = _il(grp[0])
        for a, b in zip(ms, ms[1:]):
            x = a._src_bounds[1]
            if x > W or abs(b._src_bounds[0] - x) > il:
                continue

            def cov(x0, x1):
                x0, x1 = int(max(0, x0)), int(min(W, x1))
                c = np.ones(max(0, x1 - x0))
                for ys in grp:
                    c = np.minimum(c, (gray[int(ys[0]):int(ys[4]) + 1, x0:x1] < 160).mean(axis=0))
                return x0, c
            _o, c0 = cov(x - 0.2 * il, x + 0.2 * il + 1)
            if not len(c0) or c0.max() >= 0.985:
                continue
            x0, c1 = cov(x + 0.6 * il, x + 3.0 * il)
            r = [q for q in _runs(c1 >= 0.99) if q[1] - q[0] <= 0.3 * il]
            if len(r) != 1:
                continue
            nx = x0 + (r[0][0] + r[0][1] - 1) / 2.0
            bl = barlines.get(sid) or []
            if any(abs(q - nx) < 0.5 * il for q in bl):
                continue
            barlines[sid] = sorted([nx if abs(q - x) < 0.5 * il else q for q in bl])
            a._src_bounds = (a._src_bounds[0], float(nx)) + tuple(a._src_bounds[2:])
            b._src_bounds = (float(nx),) + tuple(b._src_bounds[1:])
            for e in list(b.elements):
                if e.src_bbox and e.src_bbox[0] + e.src_bbox[2] / 2.0 < nx:
                    b.elements.remove(e)
                    a.elements.append(e)
            for q in blobs or []:
                if q.get("measure") == b.number and (q["box"][0] + q["box"][2]) / 2.0 < nx:
                    q["measure"] = a.number
                    if q.get("kind") == "head":
                        ua, ub = dict(getattr(a, "unexplained_heads", None) or {}), dict(getattr(b, "unexplained_heads", None) or {})
                        k = q.get("staff_no", 1)
                        ua[k], ub[k] = ua.get(k, 0) + 1, max(0, ub.get(k, 0) - 1)
                        a.unexplained_heads, b.unexplained_heads = ua, ub
            n += 1
    return n


def split_second_pair(score, gray, staff_groups):
    """[v10.03] 두 성부의 검은 머리가 한 음 차이로 비스듬히 붙어 선 것(왼쪽은 기둥 위, 오른쪽은 기둥 아래)을 2분음표 하나(또는 화음)로 읽은 것
    (어이얼어자리 16마디) → 두 음으로 나눈다. 두 머리 타원이 모두 꽉 차고 두 기둥이 원본에 있을 때만. 반환: 마디 번호들."""
    from score.model import Element, _alter_map
    from .ink_check import _DIA_TOP, _STEP, _flag_strokes
    from score import editing as ed
    clefs = getattr(score, "staff_clefs", None) or {}
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            if e not in m.elements or e.kind != "note" or e.is_grace or e.duration_base != 2 or not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            w, h = 1.35 * il, 1.12 * il
            c0 = e.src_bbox[1] + e.src_bbox[3] / 2.0

            def full(cx, cy):
                y0, y1, x0, x1 = int(cy - 0.5 * h), int(cy + 0.5 * h) + 1, int(cx - 0.5 * w), int(cx + 0.5 * w) + 1
                if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
                    return 0.0
                g = gray[y0:y1, x0:x1] < 140
                yy, xx = np.mgrid[y0:y1, x0:x1]
                u, v = (xx - cx) * np.cos(0.42) - (yy - cy) * np.sin(0.42), (xx - cx) * np.sin(0.42) + (yy - cy) * np.cos(0.42)
                k = (u / (0.42 * w)) ** 2 + (v / (0.32 * h)) ** 2 <= 1
                return float(g[k].mean())
            best = None
            p0 = int(round((c0 - ys[0]) / (il / 2.0)))
            for p in (p0 - 1, p0, p0 + 1):
                for xl in np.arange(e.src_bbox[0] - 0.4 * il, e.src_bbox[0] + 0.7 * il, max(1.0, 0.06 * il)):
                    for gap in (0.95, 1.05, 1.15):
                        a, b = full(xl, ys[0] + p * il / 2.0), full(xl + gap * il, ys[0] + (p + 1) * il / 2.0)
                        if min(a, b) >= 0.97 and (best is None or a + b > best[0]):
                            best = (a + b, p, float(xl), float(xl + gap * il))
            if best is None:
                continue
            _s, p, xl, xr = best
            yl, yr = ys[0] + p * il / 2.0, ys[0] + (p + 1) * il / 2.0

            def stem(xa, xb, y0, y1):
                c = (gray[int(max(0, y0)):int(y1), int(xa):int(xb) + 1] < 215).mean(axis=0)
                return (int(xa) + int(c.argmax())) if len(c) and c.max() >= 0.95 else None
            sl = stem(xl + 0.4 * il, xl + 0.85 * il, yl - 2.6 * il, yl - 0.6 * il)
            sr = stem(xr - 0.85 * il, xr - 0.4 * il, yr + 0.6 * il, yr + 2.4 * il)
            if sl is None or sr is None:
                continue
            yb = yr + 0.6 * il                                   # 아래 기둥은 원본 끝까지
            while yb < min(H, yr + 4.5 * il) and gray[int(yb), max(0, int(sr) - 1):int(sr) + 2].min() < 215:
                yb += 1
            old = [q for q in m.elements if q is e or (e.chord_group not in (-1, None) and q.chord_group == e.chord_group and q.staff_no == e.staff_no)]
            ids = {id(q) for q in old}
            cl = clefs.get(m.system) or []
            clef = cl[e.staff_no - 1] if e.staff_no - 1 < len(cl) else ("F" if e.staff_no >= 2 else "G")
            new = []
            for cx, cy, st, up, vo, pp in ((xl, yl, (float(sl), yl - 2.8 * il, yl + 0.1 * il), True, 1, p), (xr, yr, (float(sr), yr - 0.1 * il, float(yb)), False, 2, p + 1)):
                dia = _DIA_TOP.get(clef, 38) - pp
                n = Element(kind="note", duration_base=4, dotted=False, step=_STEP[dia % 7], octave=dia // 7,
                            alter=_alter_map(score.key_at(m.number)).get(_STEP[dia % 7], 0), src_bbox=(int(cx - w / 2), int(cy - h / 2), int(w), int(h)),
                            src_x=int(cx - w / 2), staff_no=e.staff_no, voice_no=vo, synthetic=True)
                n.src_stem, n.stem_dir_img, n.auto_added = st, "up" if up else "down", True
                k = _flag_strokes(gray, n, il) or 0
                n.duration_base = 4 * 2 ** min(k, 2)
                new.append(n)
            for a in score.arcs:
                if id(a.start) in ids:
                    a.start = new[0]
                if id(a.stop) in ids:
                    a.stop = new[0]
            m.elements[:] = [q for q in m.elements if id(q) not in ids] + new
            m.elements.sort(key=lambda q: (q.src_x or 0))
            out.append(m.number)
    return sorted(set(out))


def fermata_sizes(score, gray, staff_groups):
    """[v10.03] 늘임표를 원본 크기로(울게 하소서 30마디: 글꼴보다 작은 늘임표). 활 모양 잉크 덩어리의 너비를 재어 보통 글꼴 너비(2.42칸)와의 비를 둔다."""
    n = 0
    H, W = gray.shape[:2]

    def ratio(cx, cy, il):
        x0, x1, y0, y1 = int(max(0, cx - 2 * il)), int(min(W, cx + 2 * il)), int(max(0, cy - 1.3 * il)), int(min(H, cy + 1.3 * il))
        if x1 - x0 < il or y1 - y0 < il:
            return None
        k, _l, st, _c = cv2.connectedComponentsWithStats((gray[y0:y1, x0:x1] < 140).astype(np.uint8), connectivity=8)
        for x, y, w, h, ar in st[1:]:
            if 1.5 * il <= w <= 3.0 * il and 0.7 * il <= h <= 1.7 * il and abs(x0 + x + w / 2.0 - cx) < 0.25 * il and ar < 0.5 * w * h \
                    and x > 0 and y > 0 and x + w < x1 - x0 and y + h < y1 - y0:
                return float(w / (2.42 * il))
        return None
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system)
        if not grp:
            continue
        for e in m.elements:
            fs = getattr(e, "ferm_src", None)
            if fs and e.src_bbox and e.staff_no - 1 < len(grp):
                r = ratio(e.src_bbox[0] + e.src_bbox[2] / 2.0 + fs[0], e.src_bbox[1] + e.src_bbox[3] / 2.0 + fs[1], _il(grp[e.staff_no - 1]))
                if r and abs(r - 1) > 0.07:
                    e.ferm_k = r
                    n += 1
        for v in getattr(m, "nav", None) or []:
            if v.get("kind") == "bar_fermata":
                r = ratio(v["x"], v["y"], _il(grp[0]))
                if r and abs(r - 1) > 0.07:
                    v["k"] = r
                    n += 1
    return n


def drop_breath_graces(score, staff_groups):
    """[v10.03] 숨표 ','를 꾸밈음 머리로도 읽어 겹친 것(님이 오시는지 23마디) → 기둥이 없고 숨표 자리와 겹치는 꾸밈음을 이음줄째 지운다."""
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system)
        if not grp:
            continue
        il = _il(grp[0])
        br = [(e.src_bbox[0] + e.src_bbox[2] / 2.0 + a["dx"], e.src_bbox[1] + e.src_bbox[3] / 2.0 + a["dy"])
              for e in m.elements if e.src_bbox for a in e.articulations or [] if a.get("kind") == "breath" and a.get("dx") is not None]
        for e in list(m.elements):
            if e.is_grace and e.src_bbox and not getattr(e, "src_stem", None) and any(
                    abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - x) < 0.6 * il and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - y) < 0.8 * il for x, y in br):
                m.elements.remove(e)
                score.arcs = [a for a in score.arcs if a.start is not e and a.stop is not e]
                out.append(m.number)
    return out


def drop_arc_waves(score, staff_groups):
    """[v10.03] 겹친 이음줄 두 개를 물결선으로 잘못 읽은 것(농부가 2마디) → 윤곽이 이음줄 자취와 겹치는 물결선을 지운다."""
    out = []
    pts = [np.array(a.src_poly, dtype=float) for a in score.arcs if getattr(a, "src_poly", None)]
    if not pts:
        return out
    dense = []
    for p in pts:
        t = np.linspace(0, len(p) - 1, 80)
        dense.append(np.c_[np.interp(t, range(len(p)), p[:, 0]), np.interp(t, range(len(p)), p[:, 1])])
    dense = np.vstack(dense)
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system)
        if not grp:
            continue
        il = _il(grp[0])
        for e in m.elements:
            for a in list(e.articulations or []):
                if a.get("kind") != "yoseong" or not a.get("poly") or not e.src_bbox:
                    continue
                c = np.array([q for k in a["poly"] for q in k], dtype=float) + [e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0]
                d = np.sqrt(((c[:, None] - dense[None]) ** 2).sum(-1)).min(1)
                if (d < 0.3 * il).mean() > 0.85:
                    e.articulations = [q for q in e.articulations if q is not a]
                    out.append(m.number)
    return out


def short_wavy_glissandos(score, gray, staff_groups):
    """[v10.03] 바로 이웃한 두 음 사이를 비스듬히 잇는 짧은 물결(쑥대머리 4마디: 레→솔) — 가로 틈이 두 칸보다 좁아 못 찾았다."""
    from .ink_check import _ink_outline
    out = []
    H, W = gray.shape[:2]
    have = getattr(score, "glissandos", None) or []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            ns = sorted((e for e in m.elements if e.kind == "note" and not e.is_grace and e.staff_no == sn and e.src_bbox and e.chord_group in (-1, None)),
                        key=lambda e: e.src_bbox[0])
            for a, b in zip(ns, ns[1:]):
                (ax, ay, aw, ah), (bx, by, bw, bh) = a.src_bbox, b.src_bbox
                if any(g.get("start") is a for g in have) or bx - ax - aw > 2.4 * il or bx < ax + aw - 0.2 * il:
                    continue
                dy = (by + bh / 2.0) - (ay + ah / 2.0)
                if not 1.4 * il <= abs(dy) <= 5 * il:
                    continue
                x0, x1 = int(ax + 0.55 * aw), int(min(W, bx + 0.6 * bw))
                y0, y1 = int(max(0, min(ay, by))), int(min(H, max(ay + ah, by + bh)))
                raw = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
                if raw.shape[0] < il or raw.shape[1] < il:
                    continue
                g = raw.copy()
                for y in ys:
                    r = int(round(y)) - y0
                    for c in range(g.shape[1]):              # 줄 위아래에 잉크가 없으면 줄만 지운다
                        u, d = r - max(2, int(0.14 * il)), r + max(2, int(0.14 * il))
                        if 0 <= u and d < g.shape[0] and not (raw[u, c] and raw[d, c]):
                            g[u + 1:d, c] = 0
                for hx, hy, hw, hh in (a.src_bbox, b.src_bbox):
                    cv2.ellipse(g, (int(hx + hw / 2.0 - x0), int(hy + hh / 2.0 - y0)), (int(0.52 * hw), int(0.44 * hh)), -28, 0, 360, 0, -1)
                k, lab, st, _c = cv2.connectedComponentsWithStats(cv2.dilate(g, np.ones((3, 3), np.uint8)), connectivity=8)
                for j in range(1, k):
                    c = (lab == j) & (g > 0)
                    yy, xx = np.nonzero(c)
                    if len(xx) < 0.25 * il * il or np.ptp(xx) < 0.7 * il or np.ptp(yy) < 0.9 * il:
                        continue
                    # 두 머리에 모두 닿고, 두 머리를 잇는 방향을 따르며, 굵기가 고른 가는 획이어야 한다
                    s = 1 if dy > 0 else -1
                    if np.corrcoef(xx, yy * s)[0, 1] < 0.85:
                        continue
                    p = np.array([ax + aw / 2.0, ay + ah / 2.0]); q = np.array([bx + bw / 2.0, by + bh / 2.0])
                    L = float(np.hypot(*(q - p))); u = (q - p) / L
                    P = np.c_[xx + x0, yy + y0] - p
                    t, v = P @ u, P[:, 0] * -u[1] + P[:, 1] * u[0]
                    if t.min() > 0.42 * aw + 0.45 * il or t.max() < L - 0.42 * bw - 0.45 * il or np.ptp(v) > 1.0 * il:
                        continue
                    ts = t.astype(int)
                    ks = [z for z in range(ts.min(), ts.max() + 1) if (ts == z).any()]
                    mid = np.array([v[ts == z].mean() for z in ks])
                    wid = np.array([np.ptp(v[ts == z]) + 1 for z in ks])
                    mid = mid - np.polyval(np.polyfit(ks, mid, 1), ks)
                    sg = np.sign(np.where(np.abs(mid) > 0.05 * il, mid, 0))
                    sg = sg[sg != 0]
                    if len(ks) < 0.9 * il or np.median(wid) > 0.55 * il or (np.diff(sg) != 0).sum() < 3:
                        continue
                    if getattr(score, "glissandos", None) is None:
                        score.glissandos = []
                    i0, i1 = int(np.argmin(t)), int(np.argmax(t))
                    score.glissandos.append({"start": a, "stop": b, "x1": float(xx[i0] + x0), "y1": float(yy[i0] + y0), "x2": float(xx[i1] + x0), "y2": float(yy[i1] + y0),
                                             "wavy": True, "shape": _ink_outline(gray, x0, y0, x1, y1, c)})
                    out.append(m.number)
                    break
    return out


def drop_ai_doubles(items, il):
    """[v10.04] AI가 읽어 둔 코드 이름은 자리가 어긋날 수 있다. 같은 코드를 원본 그림(또는 PDF 글자)에서 바로 옆에 이미 찾았으면 AI 것은 버린다
    (그리운 금강산 18마디: F7이 두 번 그려지고 그 자리의 mp가 사라졌다)."""
    t = lambda i: (i.get("text") or "").replace(" ", "").replace("♭", "b").replace("♯", "#")
    c = lambda i: (i.get("x0", 0) + i.get("x1", 0)) / 2.0
    sure = [i for i in items if i.get("src") != "ai" and i.get("x0") is not None and t(i)]
    return [i for i in items if i.get("src") != "ai" or i.get("x0") is None or not any(
        t(q) == t(i) and abs(c(q) - c(i)) < 4 * il and abs(q.get("y", 0) - i.get("y", 0)) < 3 * il for q in sure)]


_FLAG_CP = {(8, True): "\uE240", (8, False): "\uE241", (16, True): "\uE242", (16, False): "\uE243"}


def flag_widths(score, gray, staff_groups):
    """[v10.04] 낱꼬리의 너비를 원본에 맞춘다 — 악보 글꼴마다 꼬리가 조금 넓거나 좁다(남촌·오 내 사랑: 우리 글꼴보다 넓다).
    같은 종류의 꼬리를 여럿 대어 보고 가운데 값을 그 쪽의 모든 꼬리에 쓴다. 뚜렷이 나아질 때만."""
    from collections import defaultdict
    from PIL import Image, ImageDraw
    from score import smufl
    if not smufl.font_available():
        return 0
    H, W = gray.shape[:2]
    grp_of = defaultdict(list)
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            st = getattr(e, "src_stem", None)
            if e.kind == "note" and not e.is_grace and st and e.src_bbox and e.beam_group in (-1, None) and e.staff_no - 1 < len(grp) \
                    and (getattr(e, "cue", None) or 1.0) > 0.95:
                cy = e.src_bbox[1] + e.src_bbox[3] / 2.0
                up = cy - st[1] > st[2] - cy
                if (e.duration_base, up) in _FLAG_CP:
                    grp_of[(e.duration_base, up)].append((e, st, grp[e.staff_no - 1]))
    n = 0
    ks = np.arange(0.88, 1.27, 0.03)
    for key, L in grp_of.items():
        gains = []
        for e, st, ys in L[:: max(1, len(L) // 14)]:
            il = _il(ys)
            f = smufl.get_font(smufl.size_for_staff_space(il))
            if f is None:
                return 0
            bb = f.getbbox(_FLAG_CP[key], anchor="ls")
            w, h = int(bb[2]) + 1, int(bb[3] - bb[1]) + 1
            im = Image.new("L", (w, h), 0)
            ImageDraw.Draw(im).text((0, -bb[1]), _FLAG_CP[key], fill=255, font=f, anchor="ls")
            g0 = np.asarray(im)
            tip = st[1] if key[1] else st[2]
            x0, y0 = int(round(st[0] - 0.06 * il)), int(round(tip + bb[1]))
            X = int(w * 1.3) + 2
            if x0 < 0 or y0 < 0 or x0 + X > W or y0 + h > H:
                continue
            ink = gray[y0:y0 + h, x0:x0 + X] < 140
            ok = np.ones_like(ink)
            for y in ys:                                    # 오선 줄은 견주지 않는다
                r = int(round(y)) - y0
                ok[max(0, r - 2):max(0, r + 3)] = False
            k_, lab, stt, _c = cv2.connectedComponentsWithStats((ink & ok).astype(np.uint8), connectivity=8)
            ok[:, :max(2, int(0.2 * il))] = False           # 기둥
            sc = []
            for k in list(ks) + [1.0]:
                t = np.zeros((h, X), bool)
                r = cv2.resize(g0, (max(1, int(round(w * k))), h), interpolation=cv2.INTER_LINEAR)[:, :X] > 127
                t[:, :r.shape[1]] = r
                band = cv2.dilate(t.astype(np.uint8), np.ones((3, int(0.35 * il) | 1), np.uint8)) > 0     # 꼬리 둘레만(옆 기호는 뺀다)
                a, b = t & ok, ink & ok & band
                u = (a | b).sum()
                sc.append((a & b).sum() / float(u) if u else 0.0)
            if max(sc) >= (0.6 if key[0] == 8 else 0.45):
                gains.append(sc)
        if len(gains) < 2:
            continue
        S = np.median(np.array(gains), axis=0)
        j = int(np.argmax(S[:-1]))
        if S[j] < S[-1] + 0.02:
            continue
        for e, _s, _y in L:
            e.flag_kx = float(ks[j])
            n += 1
    return n
