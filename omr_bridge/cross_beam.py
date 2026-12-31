# omr_bridge/cross_beam.py
"""[v10.90] 두 보표에 걸친 빔 — 피아노의 오른손·왼손이 한 빔을 나눠 치는 음형(An die Tauben 2~5·20·21마디).

Audiveris는 보표마다 따로 읽어, 빔을 위·아래 두 토막으로 나누거나 빔의 반대쪽에 기둥을 세운다. 여기서는 두 보표 사이의 굵은 빔을
원본에서 재고, 위 음(기둥 아래로)·아래 음(기둥 위로)이 그 빔에 실제로 닿아 있는지 보고 한 묶음으로 잇는다. 박자는 한 성부(home)로 센다."""
import cv2
import numpy as np

_DARK = 140


def _il(ys):
    return (ys[4] - ys[0]) / 4.0


def _beams(ink, il):
    """굵은 가로획 [(x0, y0, x1, y1, 두께)] — 곧은 것만"""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.0 * il)), max(2, int(0.28 * il))))
    m = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, k)
    n, lab, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for j in range(1, n):
        x, y, w, h, _a = st[j]
        if w < 1.5 * il:
            continue
        r = lab[y:y + h, x:x + w] == j
        xs = np.arange(w)
        cnt = r.sum(0)
        top = r.argmax(0)
        mid = top + (cnt - 1) / 2.0
        ok = (cnt >= 0.28 * il) & (cnt <= 0.78 * il)
        if ok.mean() < 0.75:
            continue
        p = np.polyfit(xs[ok], mid[ok], 1)
        if abs(p[0]) > 0.5 or np.median(np.abs(np.polyval(p, xs[ok]) - mid[ok])) > 0.1 * il:
            continue
        out.append((float(x), float(y + np.polyval(p, 0)), float(x + w - 1), float(y + np.polyval(p, w - 1)), float(np.median(cnt[ok]))))
    return out


def _at(b, x):
    return b[1] + (b[3] - b[1]) * (x - b[0]) / max(1.0, b[2] - b[0])


def _stem_to(ink, cx, cy, w, b, il):
    """머리(cx, cy, 폭 w)에서 빔 b까지 곧게 이어진 기둥의 x. 빔이 위면 머리 오른쪽, 아래면 왼쪽."""
    up = _at(b, cx) < cy
    side = 1 if up else -1
    best = None
    for f in np.arange(0.30, 0.68, 0.04):
        x = int(round(cx + side * f * w))
        if not (b[0] - 0.25 * il <= x <= b[2] + 0.25 * il and 1 <= x < ink.shape[1] - 1):
            continue
        yb = _at(b, x)
        a, z = (int(yb), int(cy - 0.1 * il)) if up else (int(cy + 0.1 * il), int(yb))
        if z - a < 1.2 * il:
            continue
        col = ink[max(0, a):z, x - 1:x + 2].any(1)
        v = col.mean()
        # 기둥은 가늘다: 머리와 빔 사이 세 높이에서 폭을 재어 가장 좁은 것(쐐기·이음줄이 지나는 높이가 있다)
        wide = min(int(ink[max(0, y - 1):y + 2, max(0, x - int(0.5 * il)):x + int(0.5 * il)].all(0).sum())
                   for y in (a + (z - a) // 4, (a + z) // 2, a + 3 * (z - a) // 4)) if z - a > 1.5 * il else 1
        if v > 0.97 and wide < 0.45 * il and (best is None or v > best[0]):
            best = (v, float(x))
    return None if best is None else (best[1], up)


def run(score, gray, staff_groups):
    """반환: 고친 마디 번호들"""
    H, W = gray.shape[:2]
    out = set()
    nxt = max([e.beam_group for m in score.measures for e in m.elements if e.beam_group is not None] + [0]) + 1
    for sid, grp in (staff_groups or {}).items():
        ms = [m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)
              and not any(getattr(e, "exact_on", None) is not None for e in m.elements)]      # [v11.20] PDF의 도형에서 정확히 읽은 마디는 빔도 이미 안다
        for k in range(len(grp) - 1):
            up_ys, lo_ys = grp[k], grp[k + 1]
            il = _il(up_ys)
            if any(getattr(e, "one_line", False) for m in ms for e in m.elements):
                continue
            y0, y1 = int(max(0, up_ys[0] - 2 * il)), int(min(H, lo_ys[4] + 2 * il))
            ink = gray[y0:y1] < _DARK
            bs = [(a, b + y0, c, d + y0, t) for a, b, c, d, t in _beams(ink, il)]
            if not bs:
                continue
            full = gray < _DARK
            for m in ms:
                L, R = m._src_bounds[:2]
                here = [b for b in bs if b[0] >= L - 0.6 * il and b[2] <= R + 0.6 * il]
                notes = [e for e in m.elements if e.kind == "note" and not e.is_grace and e.src_bbox and e.src_bbox[2] and e.staff_no in (k + 1, k + 2) and e.duration_base >= 4]
                used, made = set(), []
                for b in sorted(here, key=lambda q: q[0] - q[2]):
                    if b in used:
                        continue
                    # 나란한 겹빔
                    pack = [q for q in here if q is b or (min(q[2], b[2]) - max(q[0], b[0]) > 0.6 * il
                            and 0.45 * il < abs(_at(q, (max(q[0], b[0]) + min(q[2], b[2])) / 2.0) - _at(b, (max(q[0], b[0]) + min(q[2], b[2])) / 2.0)) < 1.9 * il)]
                    got = []
                    for e in notes:
                        x, y, w, h = e.src_bbox
                        s = _stem_to(full, x + w / 2.0, y + h / 2.0, w, b, il)
                        if s:
                            got.append((e, s[0], s[1]))
                    cols = []
                    for e, x, up in sorted(got, key=lambda t: t[1]):
                        if cols and abs(cols[-1][0] - x) < 0.35 * il and cols[-1][1] == up:
                            cols[-1][2].append(e)
                        else:
                            cols.append([x, up, [e]])
                    if len(cols) < 2 or len({c[1] for c in cols}) < 2 or len({e.staff_no for c in cols for e in c[2]}) < 2:
                        continue                              # 한쪽으로만 선 보통 빔
                    if any(e.staff_no != (k + 2 if c[1] else k + 1) for c in cols for e in c[2]) and not (
                            all(c[1] for c in cols if c[2][0].staff_no == k + 2)):
                        continue
                    if abs(cols[0][0] - b[0]) > 0.6 * il or abs(cols[-1][0] - b[2]) > 0.6 * il:
                        # 빔의 양 끝에는 반드시 기둥이 있다 — 없으면 읽지 못한 음이 있는 것이다. 붙은 음만이라도 바르게 그린다
                        pass
                    used.update(pack)
                    for x, up, es in cols:
                        mine = [q for q in pack if q[0] - 0.3 * il <= x <= q[2] + 0.3 * il]
                        lev = max(1, len(mine))
                        ys = [e.src_bbox[1] + e.src_bbox[3] / 2.0 for e in es]
                        yb = [_at(q, x) for q in mine] or [_at(b, x)]
                        tip = min(yb) - b[4] / 2.0 if up else max(yb) + b[4] / 2.0
                        for e in es:
                            if e.duration_base != 4 * 2 ** lev and lev <= 3:
                                e.duration_base = 4 * 2 ** lev
                            e.src_stem = (x, tip, max(ys)) if up else (x, min(ys), tip)
                            e.src_beams = list(mine) or [b]
                            e.stem_dir_img = "up" if up else "down"
                            e.beam_group, e.knee, e.beam_cut = nxt, True, None
                            e._orig = (e.step, e.octave, e.duration_base, e.src_x)
                    tup = [bool(e.in_triplet) for c in cols for e in c[2]]
                    if any(tup) and not all(tup):            # 묶음의 일부만 셋잇단으로 읽은 것은 숫자를 보고 한 것이 아니다 — 뒤의 셋잇단 단계가 다시 정한다
                        for c in cols:
                            for e in c[2]:
                                e.in_triplet, e.tup_src, e.tup_hide = False, None, False
                    nxt += 1
                    made.append((min(c[0] for c in cols), max(c[0] for c in cols), [e for c in cols for e in c[2]]))
                    out.add(m.number)
                # 박자는 한 성부로: 이어지는 묶음들은 모두 같은 성부, 음이 가장 많은 보표의 것으로
                made.sort(key=lambda t: t[0])
                while made:
                    row, rest = [made[0]], []
                    for g in made[1:]:
                        (row if g[0] > row[-1][1] else rest).append(g)
                    es = [e for g in row for e in g[2]]
                    sn = max({e.staff_no for e in es}, key=lambda q: sum(e.staff_no == q for e in es))
                    v = min(e.voice_no for e in es if e.staff_no == sn)
                    for e in es:
                        e.home = (sn, v)
                    made = rest
    return sorted(out)
