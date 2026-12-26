# -*- coding: utf-8 -*-
"""[v9.70] 원본 모양 재기 2 — 크기·기울기·곡선·간격을 원본 잉크에서 재어 적는다. fix_volta_runs만 음악 내용(볼타 번호)을 바꾼다.

  fix_volta_runs        줄을 넘어 이어지는 볼타의 번호(행진 23~24마디)
  measure_volta_labels  볼타 안 번호 그림의 자리·굵기, 왼쪽 다리 x(통일송·청산에 살리라)
  measure_cue_heads     작게 찍힌 음표의 크기 비율(뭉게구름 위 성부)
  assign_dots           두 성부 점의 세로·가로 자리(아래 성부 점은 아래 칸)
  measure_key_xs        조표 기호 하나하나의 x(봄이 오면·음악사)
  measure_hairpins      쐐기 두 선의 기울기(하얀 겨울로 간다 19마디)
  refit_arcs            이음줄 곡선을 원본 잉크에 다시 맞춤(태평가 5마디)
  find_offstaff_rests   모델에 없는 오선 밖 네모 쉼표(그리기만), 여러 마디 쉼표의 굵은 막대
  hide_unprinted_tuplets 원본에 3을 찍지 않은 셋잇단의 숫자 숨김(그리운 금강산 22마디)
"""
import cv2
import numpy as np

from .ink_check import _ccs
from .source_extras import _il, _no_staff


def fix_volta_runs(score):
    """볼타가 줄 끝에서 도돌이 없이 다음 줄로 이어지면 같은 번호다. 도돌이 뒤에 새로 시작하면 앞 번호보다 커야 한다.
    이어지는 조각에는 ending_cont(왼쪽 다리와 번호를 그리지 않음)를 적는다. 반환: 번호를 고친 마디들."""
    ms = sorted(score.measures, key=lambda q: q.number)
    runs = []
    for m in ms:
        m.ending_cont = False
        if not getattr(m, "ending", None):
            continue
        p = runs[-1][-1] if runs else None
        if p is not None and p.number == m.number - 1 and p.ending == m.ending and p.system == m.system \
                and p.end_barline != "repeat_end":
            runs[-1].append(m)
        else:
            runs.append([m])
    out = []
    for a, b in zip(runs, runs[1:]):
        p, q = a[-1], b[0]
        if p.number != q.number - 1:
            continue
        num = q.ending
        if p.end_barline in ("normal", "") and p.system != q.system:
            num = p.ending
            q.ending_cont = True
        elif p.end_barline == "repeat_end" and q.ending <= p.ending:
            num = p.ending + 1
        if num != q.ending:
            for m in b:
                m.ending = num
                out.append(m.number)
    return out


def measure_volta_labels(score, gray, staff_groups):
    H, W = gray.shape[:2]
    ink = gray < 140
    ms = sorted(score.measures, key=lambda q: q.number)
    n = 0
    for i, m in enumerate(ms):
        p = ms[i - 1] if i else None
        if not getattr(m, "ending", None) or getattr(m, "ending_cont", False) or getattr(m, "ending_src", None) \
                or (p is not None and p.ending == m.ending and p.system == m.system and p.end_barline != "repeat_end"):
            continue
        yy = getattr(m, "ending_ys", None)
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not yy or not grp or not bd:
            continue
        il = _il(grp[0])
        y0 = int(yy[0])
        xa, xb = int(max(0, bd[0] - 0.8 * il)), int(min(W, bd[0] + 6.0 * il))
        ya, yb = int(max(0, y0 - 0.4 * il)), int(min(H, y0 + 2.9 * il))
        reg = ink[ya:yb, xa:xb].astype(np.uint8)
        nn, lab, st, _c = _ccs(reg, 8)
        cand = []
        for j in range(1, nn):
            bx, by, bw, bh, ar = (int(v) for v in st[j])
            if 0.9 * il <= bh <= 2.0 * il and 0.3 * il <= bw <= 1.3 * il and by > 0.1 * il and by + bh < reg.shape[0] and bx > 0:
                dots = [k for k in range(1, nn) if k != j and 0.12 * il <= st[k][2] <= 0.5 * il and 0.12 * il <= st[k][3] <= 0.5 * il
                        and 0 < st[k][0] - (bx + bw) < 0.6 * il and abs(st[k][1] + st[k][3] - by - bh) < 0.3 * il]
                if dots:
                    cand.append((bx, by, bw, bh, ar, int(st[dots[0]][0] + st[dots[0]][2])))
        if not cand:
            continue
        bx, by, bw, bh, ar, xd = min(cand)
        comp = lab[by:by + bh, bx:bx + bw] > 0
        thick = float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3).max()) * 2 / max(1.0, bh)
        src = {"text": f"{m.ending}.", "x0": float(xa + bx), "x1": float(xa + xd), "y": float(ya + by + bh / 2.0), "h": float(bh)}
        if thick >= 0.17:
            src["face"] = "times-b"
        # 왼쪽 다리: 번호 왼쪽 1.6칸 안의 긴 세로줄
        cols = [c for c in range(max(0, bx - int(1.6 * il)), bx - 1)
                if reg[int(0.6 * il):int(1.9 * il), c].mean() > 0.95]
        if cols:
            src["lx"] = float(xa + np.mean([c for c in cols if cols[-1] - c <= 0.3 * il]))
            lx_, yl = int(round(src["lx"])), y0 + int(0.5 * il)          # [v9.98] 다리가 어디까지 내려오나
            while yl < min(H, y0 + 3.6 * il) and ink[yl, max(0, lx_ - 1):lx_ + 2].any():
                yl += 1
            if 1.0 * il <= yl - y0 <= 3.4 * il:
                m.ending_leg = float(yl - y0)
        m.ending_src = src
        n += 1
    return n


def _head_radius(gray, box, il, ys):
    x, y, w, h = box
    H, W = gray.shape[:2]
    cx, cy = x + w / 2.0, y + h / 2.0
    x0, x1 = int(max(0, cx - 1.0 * il)), int(min(W, cx + 1.0 * il))
    y0, y1 = int(max(0, cy - 0.9 * il)), int(min(H, cy + 0.9 * il))
    reg = _no_staff((gray[y0:y1, x0:x1] < 140).astype(np.uint8), ys, y0, il)
    if reg.size == 0:
        return 0.0
    d = cv2.distanceTransform(cv2.copyMakeBorder(reg, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)
    r = int(0.3 * il)
    c = d[max(0, int(cy - y0) + 1 - r):int(cy - y0) + 2 + r, max(0, int(cx - x0) + 1 - r):int(cx - x0) + 2 + r]
    return float(c.max()) / il if c.size else 0.0


def measure_cue_heads(score, gray, staff_groups):
    """검은 머리의 안쪽 반지름을 재어, 쪽의 보통 머리보다 뚜렷이 작은(0.6~0.86배) 음에 e.cue(크기 비율)를 적는다. 한 마디·한 성부의
    검은 음 과반이 작을 때 그 성부 전체(빈 머리 포함)에. 반환: 음 수."""
    rad, groups = [], {}
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or not e.src_bbox or e.staff_no - 1 >= len(grp) or getattr(e, "head", ""):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            r = _head_radius(gray, e.src_bbox, il, ys) if e.duration_base >= 4 else None
            groups.setdefault((m.number, e.staff_no, e.voice_no), []).append((e, r))
            if r:
                rad.append(r)
    if len(rad) < 8:
        return 0
    big = float(np.percentile(rad, 70))
    small = [r for r in rad if 0.55 * big <= r <= 0.86 * big]
    if len(small) < 3 or big <= 0.3:
        return 0
    k = float(np.median(small)) / big
    n = 0
    for v in groups.values():
        rs = [r for _e, r in v if r]
        if rs and sum(1 for r in rs if 0.55 * big <= r <= 0.86 * big) * 2 > len(rs):
            for e, _r in v:
                e.cue = round(min(0.86, max(0.6, k)), 3)
                n += 1
    return n


def assign_dots(score, gray, staff_groups):
    """점음표들의 점을 원본에서 하나씩 짝지어 dot_dx·dot_dy(머리 가운데 기준)를 적는다. 반환: 적은 수."""
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            els = [e for e in m.elements if e.staff_no == sn and e.src_bbox and e.kind == "note" and not e.is_grace]
            dotted = [e for e in els if e.dotted and not e.double_dot]
            done = set()
            for e in dotted:
                if id(e) in done:
                    continue
                col = [q for q in dotted if abs(q.src_bbox[0] - e.src_bbox[0]) < 0.9 * il]
                done |= {id(q) for q in col}
                xr = max(q.src_bbox[0] + q.src_bbox[2] for q in col)
                stop = [q.src_bbox[0] for q in els if q.src_bbox[0] > xr + 0.1 * il]
                x0, x1 = int(xr + 0.08 * il), int(min([W, xr + 2.4 * il] + [s - 0.04 * il for s in stop]))
                y0 = int(max(0, min(q.src_bbox[1] for q in col) - 0.9 * il))
                y1 = int(min(H, max(q.src_bbox[1] + q.src_bbox[3] for q in col) + 0.9 * il))
                if x1 - x0 < 0.4 * il:
                    continue
                reg = _no_staff((gray[y0:y1, x0:x1] < 140).astype(np.uint8), ys, y0, il)
                nn, _l, st, cc = _ccs(reg, 8)
                ds = [(float(cc[j][0]) + x0, float(cc[j][1]) + y0) for j in range(1, nn)
                      if 0.2 * il <= st[j][2] <= 0.55 * il and 0.2 * il <= st[j][3] <= 0.55 * il
                      and abs(int(st[j][2]) - int(st[j][3])) <= 0.16 * il and st[j][4] >= 0.62 * st[j][2] * st[j][3]
                      and st[j][0] > 0 and st[j][0] + st[j][2] < reg.shape[1] and st[j][1] > 0 and st[j][1] + st[j][3] < reg.shape[0]]
                if not ds:
                    continue
                left = min(d[0] for d in ds)
                ds = sorted((d for d in ds if d[0] - left < 0.45 * il), key=lambda d: d[1])
                col.sort(key=lambda q: q.src_bbox[1])
                if len(ds) != len(col):
                    continue
                pr = [(q, d[0] - (q.src_bbox[0] + q.src_bbox[2] / 2.0), d[1] - (q.src_bbox[1] + q.src_bbox[3] / 2.0))
                      for q, d in zip(col, ds)]
                if any(abs(dy) > 1.0 * il for _q, _dx, dy in pr):
                    continue
                for q, dx, dy in pr:
                    q.dot_dx, q.dot_dy = float(dx), float(dy)
                    n += 1
    return n


def measure_key_xs(score, gray, staff_groups, staff_clefs):
    """줄 머리·줄 가운데 조표의 기호마다 가운데 x를 원본에서 잰다 → header_x[줄][보표]["key_xs"], measure.key_xs. 반환: 잰 조표 수."""
    from . import brush
    from score import layout as sl
    from score.render import _key_positions, _KEY_SHIFT
    cp = {"accidentalFlat": "\uE260", "accidentalNatural": "\uE261", "accidentalSharp": "\uE262"}
    H, W = gray.shape[:2]
    hx = getattr(score, "header_x", None) or {}
    ms = sorted(score.measures, key=lambda q: q.number)

    def fit(items, ys, clef, xa, xb):
        il = _il(ys)
        ref, sh = sl.CLEF_DIA.get(clef, sl.CLEF_DIA["G"])[0], _KEY_SHIFT.get(clef, 0)
        y0, y1 = int(max(0, ys[0] - 3 * il)), int(min(H, ys[4] + 3 * il))
        xa, xb = int(max(0, xa)), int(min(W, xb))
        if xb - xa < 0.8 * il:
            return None
        reg = _no_staff((gray[y0:y1, xa:xb] < 140).astype(np.uint8), ys, y0, il)
        fat = cv2.dilate(reg, np.ones((3, 3), np.uint8)).astype(np.float32)
        xs, last = [], -1.0
        for g, dia in items:
            t = brush._template(cp[g], 4 * il)
            if t is None:
                return None
            t = (np.asarray(t) > 0).astype(np.float32)
            th, tw = t.shape
            cy = ys[0] + (ref - (dia - sh)) * il / 2.0 - y0
            top = cy - th / 2.0 - (0.52 * il if g == "accidentalFlat" else 0.0)      # ♭은 머리가 아래쪽
            a, b = int(max(0, top - 0.35 * il)), int(min(fat.shape[0], top + th + 0.35 * il))
            c0 = int(max(0, last - tw / 2.0 + 0.3 * il)) if last >= 0 else 0
            sub = fat[a:b, c0:]
            if sub.shape[0] < th or sub.shape[1] < tw:
                return None
            r = cv2.matchTemplate(sub, t, cv2.TM_CCORR) / t.sum()
            row = r.max(axis=0)
            if row.max() < 0.72:
                return None
            good = np.nonzero(row >= row.max() - 0.04)[0]
            g0 = [good[0]]                                  # 가장 왼쪽의 좋은 자리 묶음
            for v in good[1:]:
                if v - g0[-1] > 2:
                    break
                g0.append(v)
            last = c0 + float(np.mean(g0)) + tw / 2.0
            xs.append(last + xa)
        return [float(v) for v in xs]
    n = 0
    first = {}
    for m in ms:
        first.setdefault(m.system, m)
    for sid, per in hx.items():
        m = first.get(sid)
        grp = (staff_groups or {}).get(sid) or []
        for sn, d in (per or {}).items():
            if not d or d.get("key") is None or m is None or sn - 1 >= len(grp) or d.get("nokey") or d.get("cancel_x") is not None:
                continue
            cl = (staff_clefs or {}).get(sid) or []
            clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
            il = _il(grp[sn - 1])
            it = _key_positions(score.key_at(m.number), clef)
            xs = fit(it, grp[sn - 1], clef, d["key"] - 0.3 * il, d["key"] + (d.get("key_w") or il) + 0.5 * il) if len(it) >= 2 else None
            if xs:
                d["key_xs"] = xs
                n += 1
    for m in ms:
        bd = getattr(m, "_src_bounds", None)
        grp = (staff_groups or {}).get(m.system) or []
        if getattr(m, "key_change", None) is None or first.get(m.system) is m or not bd or not grp:
            continue
        prev, new = score.key_at(m.number - 1), m.key_change
        cl = (staff_clefs or {}).get(m.system) or []
        fx = [e.src_bbox[0] for e in m.elements if e.src_bbox and e.staff_no == 1]
        if not fx:
            continue
        clef = cl[0] if cl else "G"
        a, b = _key_positions(prev, clef), _key_positions(new, clef)
        gone = [] if not a else a if (not b or (prev > 0) != (new > 0)) else a[len(b):] if len(a) > len(b) else []
        items = [("accidentalNatural", q) for _g, q in gone] + b
        il = _il(grp[0])
        xs = fit(items, grp[0], clef, bd[0] + 0.1 * il, min(fx) - 0.05 * il) if items else None
        if xs:
            m.key_xs = xs
            n += 1
        elif gone and b:
            xs = fit(b, grp[0], clef, bd[0] + 0.1 * il, min(fx) - 0.05 * il)      # 제자리표 없이 새 조표만 찍은 악보
            if xs and xs[0] - bd[0] < 1.6 * il:
                m.key_xs = [None] * len(gone) + xs
                n += 1
    return n


def _trace_line(ink, xs, ye, tol):
    """예상 높이 ye(x) 둘레 tol 안의 가는 잉크 토막 가운데들 → (xs, ys)."""
    H, W = ink.shape
    ox, oy = [], []
    for x, y in zip(xs, ye):
        xi = int(round(x))
        if not 0 <= xi < W:
            continue
        a, b = int(max(0, y - tol)), int(min(H, y + tol + 1))
        c = np.nonzero(ink[a:b, xi])[0]
        if not len(c):
            continue
        runs = np.split(c, np.nonzero(np.diff(c) > 1)[0] + 1)
        r = min(runs, key=lambda q: abs(a + q.mean() - y))
        if len(r) <= max(3, 0.45 * tol + 2):
            ox.append(x)
            oy.append(a + float(r.mean()))
    return np.array(ox), np.array(oy)


def measure_hairpins(score, gray, staff_groups):
    """쐐기의 위·아래 선을 따로 재어 양 끝 높이(hp.y 기준 네 값: 위 왼쪽·위 오른쪽·아래 왼쪽·아래 오른쪽)를 hp.lines에 적는다."""
    ink = gray < 140
    ils = [_il(g) for gs in (staff_groups or {}).values() for g in gs]
    il = float(np.median(ils)) if ils else 20.0
    n = 0
    for hp in getattr(score, "hairpins", None) or []:
        if hp.x1 is None or hp.y is None or not hp.h or getattr(hp, "text", None) or hp.x2 - hp.x1 < 2 * il:
            continue
        xs = np.arange(hp.x1 + 0.1 * (hp.x2 - hp.x1), hp.x2 - 0.1 * (hp.x2 - hp.x1), max(1.0, 0.1 * il))
        f = (xs - hp.x1) / (hp.x2 - hp.x1)
        if hp.kind != "cresc":
            f = 1 - f
        wide = f > 0.35
        if wide.sum() < 10:
            continue
        res = []
        for sg in (-1, 1):
            ox, oy = _trace_line(ink, xs[wide], (hp.y + sg * hp.h / 2.0 * f)[wide], 0.45 * il)
            if len(ox) < 0.6 * wide.sum():
                break
            for _k in range(3):
                p = np.polyfit(ox, oy, 1)
                ok = np.abs(np.polyval(p, ox) - oy) < 0.1 * il
                if ok.sum() < 0.6 * len(ox):
                    break
                ox, oy = ox[ok], oy[ok]
            if np.abs(np.polyval(p, ox) - oy).mean() > 0.08 * il:
                break
            res += [float(np.polyval(p, hp.x1) - hp.y), float(np.polyval(p, hp.x2) - hp.y)]
        if len(res) != 4:
            continue
        tip = 0 if hp.kind == "cresc" else 1
        if abs(res[tip] - res[2 + tip]) > 0.5 * il or res[1 - tip] >= res[3 - tip]:
            continue
        hp.lines = tuple(res)
        n += 1
    return n


def refit_arcs(score, gray, staff_groups):
    """이음줄·붙임줄의 원본 곡선(src_curve…)을 잉크에 다시 맞춘다. 곡선 둘레 0.5칸 안에서 선을 70% 넘게 따라갈 수 있고, 전보다
    잉크에 잘 붙을 때만. 끝은 같은 선이 이어지는 만큼 1.2칸까지 늘린다. 반환: 고친 수."""
    H, W = gray.shape[:2]
    sysof = {id(e): m.system for m in score.measures for e in m.elements}
    clean = {}
    n = 0
    for a in score.arcs:
        for nm, host in (("src_curve", a.start), ("src_curve_a", a.start), ("src_curve_b", a.stop)):
            c = getattr(a, nm, None)
            sid = sysof.get(id(host))
            grp = (staff_groups or {}).get(sid) or []
            sn = getattr(host, "staff_no", 1) or 1
            if c is None or sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = _il(ys)
            if c[6] - c[0] < 1.4 * il:
                continue
            if (sid, sn) not in clean:
                y0, y1 = int(max(0, ys[0] - 7 * il)), int(min(H, ys[4] + 7 * il))
                clean[(sid, sn)] = (y0, _no_staff((gray[y0:y1] < 140).astype(np.uint8), ys, y0, il) > 0)
            y0, ink = clean[(sid, sn)]
            t = np.linspace(0, 1, max(30, int((c[6] - c[0]) / (0.12 * il))))
            px = (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[2] + 3 * (1 - t) * t ** 2 * c[4] + t ** 3 * c[6]
            py = (1 - t) ** 3 * c[1] + 3 * (1 - t) ** 2 * t * c[3] + 3 * (1 - t) * t ** 2 * c[5] + t ** 3 * c[7]
            chord = c[1] + (c[7] - c[1]) * (px - c[0]) / (c[6] - c[0])
            best = None                                    # 불룩한 정도가 다른 곡선(태평가·신고산타령)은 여러 배율로 가장 잘 붙는 것을 찾는다
            for k in (1.0, 0.85, 1.15, 0.7, 1.3, 0.55, 1.5, 0.4, 1.8):
                qy = chord + (py - chord) * k
                tx_, ty_ = _trace_line(ink, px, qy - y0, 0.3 * il)
                v = len(tx_) / float(len(px)) - (0.0 if k == 1.0 else 0.05)
                if best is None or v > best[0]:
                    best = (v, qy)
                if k == 1.0 and v > 0.93:
                    break
            ox, oy = _trace_line(ink, px, best[1] - y0, 0.45 * il)
            if len(ox) < 0.7 * len(px):
                continue
            near = np.array([min(abs(v + y0 - ly) for ly in ys) > 0.12 * il for v in oy])
            if near.sum() < 0.55 * len(px):
                continue
            ox, oy = ox[near], oy[near]
            mid, sc = (c[0] + c[6]) / 2.0, (c[6] - c[0]) / 2.0
            u, w = (ox - mid) / sc, np.ones(len(ox), bool)
            for _k in range(4):
                p = np.polyfit(u[w], oy[w], 4 if c[6] - c[0] > 12 * il else 3)
                w = np.abs(np.polyval(p, u) - oy) < 0.13 * il
                if w.sum() < 0.6 * len(u):
                    break
            if w.sum() < 0.6 * len(u):
                continue
            before = np.interp(ox, px, py - y0) - oy
            if np.mean(np.abs(before) < 0.12 * il) > 0.93:
                continue
            f = lambda x: float(np.polyval(p, (x - mid) / sc))
            lo, hi = float(c[0]), float(c[6])
            if max(abs(f(lo) + y0 - c[1]), abs(f(hi) + y0 - c[7])) > 1.2 * il:
                continue
            for side in (-1, 1):
                x, miss = (lo if side < 0 else hi), 0
                end = x
                while abs(x - end) < 1.2 * il and miss < 0.12 * il:
                    x += side
                    y = f(x)
                    if not (0 <= int(x) < W and 0 <= int(y) < ink.shape[0]) or abs(x - (lo if side < 0 else hi)) > 1.2 * il:
                        break
                    col = ink[max(0, int(y - 0.12 * il)):int(y + 0.12 * il) + 1, int(x)]
                    tall = ink[max(0, int(y - 0.45 * il)):int(y + 0.45 * il) + 1, int(x)].mean() > 0.6
                    if col.any() and not tall:
                        end, miss = x, 0
                    else:
                        miss += 1
                lo, hi = (end, hi) if side < 0 else (lo, end)
            L = hi - lo
            dp = np.polyder(p)
            g = lambda x: float(np.polyval(dp, (x - mid) / sc)) / sc
            ym = [f(lo), f(lo + L / 3.0), f(lo + 2 * L / 3.0), f(hi)]
            # 네 점(양 끝·1/3·2/3)을 지나는 3차 베지어(가로는 고르게)
            q1 = (-5 * ym[0] + 18 * ym[1] - 9 * ym[2] + 2 * ym[3]) / 6.0
            q2 = (2 * ym[0] - 9 * ym[1] + 18 * ym[2] - 5 * ym[3]) / 6.0
            setattr(a, nm, (lo, ym[0] + y0, lo + L / 3.0, q1 + y0, lo + 2 * L / 3.0, q2 + y0, hi, ym[3] + y0))
            if nm == "src_curve":
                # 끝이 가파르고 가운데가 평평한 긴 호는 3차 곡선 하나로 담기지 않는다 — 따라간 점 그대로 그린다
                gx = np.linspace(lo, hi, max(8, int(L / (0.35 * il))))
                kx, ky = ox[w], oy[w]
                pts = []
                for x in gx:
                    q = np.abs(kx - x) <= 0.3 * il
                    pts.append((float(x), (float(np.median(ky[q])) if q.sum() >= 2 else f(x)) + y0))
                yy = np.array([v for _x, v in pts])
                yy[1:-1] = (yy[:-2] + 2 * yy[1:-1] + yy[2:]) / 4.0
                a.src_poly = [(x, float(v)) for (x, _v), v in zip(pts, yy)]
            n += 1
    return n


def find_offstaff_rests(score, gray, staff_groups):
    """모델에 없는 네모 쉼표가 오선 밖(위·아래 4칸)에 찍힌 것(다른 성부의 온쉼표 — 하얀 겨울로 간다 36~38마디)과, 쉼표뿐인 마디의
    굵은 막대(여러 마디 쉼표)를 원본 자리에 그리기만 한다. 마디 박자는 이미 맞으므로 셈에는 넣지 않는다. 반환: 수."""
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        bd = getattr(m, "_src_bounds", None)
        grp = (staff_groups or {}).get(m.system) or []
        if not bd or not grp:
            continue
        x0, x1 = int(max(0, bd[0])), int(min(W, bd[1] if bd[1] < 1e8 else W))
        if x1 - x0 < 10:
            continue
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            mine = [e for e in m.elements if e.staff_no == sn]
            up = grp[sn - 2][4] if sn > 1 else 0
            dn = grp[sn][0] if sn < len(grp) else H
            for ya, yb in ((max(up + 0.5 * il, ys[0] - 3.2 * il), ys[0] - 0.12 * il), (ys[4] + 0.12 * il, min(dn - 0.5 * il, ys[4] + 3.2 * il))):
                ya, yb = int(max(0, ya)), int(min(H, yb))
                if yb - ya < il:
                    continue
                reg = (gray[ya:yb, x0:x1] < 140).astype(np.uint8)
                core = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(3, int(0.32 * il)), max(3, int(0.8 * il))), np.uint8))
                nn, _l, st, _c = _ccs(core, 8)
                for j in range(1, nn):
                    bx, by, bw, bh, ar = (int(v) for v in st[j])
                    if not (0.9 * il <= bw <= 1.7 * il and 0.32 * il <= bh <= 0.65 * il and ar >= 0.93 * bw * bh):
                        continue
                    cx, cy = x0 + bx + bw / 2.0, ya + by + bh / 2.0
                    if any(e.kind == "rest" and e.src_bbox and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 1.2 * il
                           and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cy) < 1.0 * il for e in mine):
                        continue
                    # 둘레가 비어 있어야 한다(빔·글자 거르기). 위나 아래에 덧줄 하나는 괜찮다
                    a, b = max(0, by - int(0.35 * il)), min(reg.shape[0], by + bh + int(0.35 * il))
                    c, d = max(0, bx - int(0.7 * il)), min(reg.shape[1], bx + bw + int(0.7 * il))
                    box = reg[a:b, c:d].copy()
                    box[by - a - 1 if by - a > 0 else 0:by - a + bh + 1, max(0, bx - c - 1):bx - c + bw + 1] = 0
                    rows = np.nonzero(box.any(axis=1))[0]
                    led = ""
                    if len(rows):
                        if rows.max() - rows.min() > 0.2 * il:
                            continue
                        r = a + rows.mean()
                        led = "top" if abs(r - by) < 0.25 * il else "bot" if abs(r - by - bh) < 0.25 * il else "?"
                        if led == "?":
                            continue
                    if sum(1 for v in (getattr(m, "nav", None) or []) if v.get("kind") == "src_rest" and abs(v["x"] - cx) < il):
                        continue
                    m.nav = list(getattr(m, "nav", None) or []) + [
                        {"kind": "src_rest", "x": float(cx), "y": float(cy), "hw": float(bw), "h": float(bh), "text": led, "symbol_only": True}]
                    n += 1
            if mine and all(e.kind == "rest" for e in mine) and len(mine) == 1:
                ya, yb = int(ys[2] - 0.5 * il), int(ys[2] + 0.5 * il) + 1
                reg = (gray[ya:yb, x0:x1] < 140).astype(np.uint8)
                core = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(3, int(0.35 * il)), int(4 * il)), np.uint8))
                nn, _l, st, _c = _ccs(core, 8)
                bars = [st[j] for j in range(1, nn) if st[j][2] >= 4 * il]
                if len(bars) == 1:
                    b = bars[0]
                    m.nav = list(getattr(m, "nav", None) or []) + [
                        {"kind": "multi_rest", "x": float(x0 + b[0] + b[2] / 2.0), "y": float(ys[2]), "hw": float(b[2]),
                         "h": float(b[3]), "symbol_only": True}]
                    mine[0].drawn_as_bar = True
                    n += 1
    return n


def hide_unprinted_tuplets(score, gray, staff_groups):
    """원본에 숫자 3도 괄호도 찍히지 않은 셋잇단(관례로 생략한 것)은 숫자를 그리지 않는다(els[0].tup_hide). 반환: 수."""
    from . import brush
    from score.model import tuplet_groups
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for els, _c in tuplet_groups(m.elements):
            els = [e for e in els if e.src_bbox]
            if len(els) < 2 or els[0].staff_no - 1 >= len(grp) or getattr(els[0], "tup_src", None):
                continue
            ys = grp[els[0].staff_no - 1]
            il = _il(ys)
            xa = int(max(0, min(e.src_bbox[0] for e in els) - 0.6 * il))
            xb = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in els) + 0.9 * il))
            seen = False
            for ya, yb in ((ys[0] - 5.0 * il, ys[0] + 0.2 * il), (ys[4] - 0.2 * il, ys[4] + 4.0 * il)):
                ya, yb = int(max(0, ya)), int(min(H, yb))
                r = gray[ya:yb, xa:xb] < 140
                if not r.size:
                    continue
                tp = brush.find_tuplet3(r, il)
                lo = _no_staff(r.astype(np.uint8), ys, ya, il)
                nn, _l, st, _c2 = _ccs(lo, 8)
                line = any(st[j][2] >= 1.0 * il and st[j][3] <= 0.9 * il and st[j][4] <= 0.3 * il * st[j][2] for j in range(1, nn))
                seen = seen or line or bool(tp and tp[0] >= 0.5)
            if not seen:
                els[0].tup_hide = True
                n += 1
    return n


def measure_gugak_time_x(score, gray, staff_groups):
    """국악식 박자표(10 / ♪)의 숫자 가운데 x(강원도아리랑). header_x에 자리가 없는 보표만."""
    if not str(getattr(score, "ts_symbol", "") or "").startswith("gugak:") or not score.measures:
        return 0
    ms = sorted(score.measures, key=lambda q: q.number)
    grp = (staff_groups or {}).get(ms[0].system) or []
    score.header_x = getattr(score, "header_x", None) or {}
    n = 0
    for sn, ys in enumerate(grp, 1):
        d = score.header_x.setdefault(ms[0].system, {}).setdefault(sn, {})
        fx = [e.src_bbox[0] for e in ms[0].elements if e.src_bbox and e.staff_no == sn]
        if d.get("time") is not None or not fx or (d.get("key") is None and d.get("clef") is None):
            continue
        il = _il(ys)
        x0 = int(d["key"] + (d.get("key_w") or il) + 0.15 * il) if d.get("key") is not None else int(d["clef"] + 1.6 * il)
        x1 = int(min(fx) - 0.2 * il)
        if x1 - x0 < il:
            continue
        reg = (gray[int(ys[0]):int(ys[2]), x0:x1] < 140).astype(np.uint8)
        core = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(2, int(0.17 * il)),) * 2, np.uint8))
        if core.shape[1] and core.any(axis=0).mean() > 0.9:      # [v10.03] 굵은 오선 줄이 통째로 남으면 세로로 더 긴 잉크만
            core = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((int(0.17 * il) + 3, max(2, int(0.17 * il))), np.uint8))
        cols = np.nonzero(core.any(axis=0))[0]
        g_ = np.nonzero(np.diff(cols) > 0.8 * il)[0]            # [v10.03] 뒤에 아직 못 읽은 꾸밈음이 있으면 숫자 덩어리까지만(경복궁타령)
        if len(g_) and cols[g_[0]] - cols[0] >= 0.5 * il:
            cols = cols[:g_[0] + 1]
        if len(cols) and 0.5 * il <= cols[-1] - cols[0] <= 3.2 * il:
            d["time"] = float(x0 + (cols[0] + cols[-1]) / 2.0)
            n += 1
    return n


def join_shared_stems(score, gray, staff_groups):
    """같은 기둥(x가 같고 세로로 겹침)에 붙은 두 음이 따로 읽힌 것을 한 화음으로 묶는다(하얀 겨울로 간다 36~37마디 옥타브 — 빔에
    묶인 음 위에 꼬리 달린 음을 겹쳐 그렸다). 길이가 같고, 묶어도 마디가 맞을 때만. 반환: 묶은 수."""
    from score import editing as ed
    good = ("ok", "anacrusis", "time_change")
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        els = [e for e in m.elements if e.kind == "note" and not e.is_grace and e.src_bbox and getattr(e, "src_stem", None)
               and e.staff_no - 1 < len(grp)]
        for a in els:                                     # 화음 안에서 한 음만 빔에 묶인 것 — 나머지도 같은 빔에
            if a.beam_group not in (-1, None) and a.chord_group not in (-1, None):
                for b in els:
                    if b.chord_group == a.chord_group and b.beam_group in (-1, None) and b.staff_no == a.staff_no \
                            and b.duration_base == a.duration_base:
                        b.beam_group = a.beam_group
                        n += 1
        for a in els:
            for b in els:
                if a is b or a.staff_no != b.staff_no or b.chord_group not in (-1, None) or a.duration_base != b.duration_base \
                        or a.dotted != b.dotted or (a.chord_group not in (-1, None) and a.chord_group == b.chord_group):
                    continue
                il = _il(grp[a.staff_no - 1])
                sa, sb = a.src_stem, b.src_stem
                if abs(sa[0] - sb[0]) > 0.15 * il or min(sa[2], sb[2]) - max(sa[1], sb[1]) < 1.5 * il \
                        or abs(a.src_bbox[1] - b.src_bbox[1]) < 0.4 * il or b.beam_group not in (-1, None):
                    continue
                st0 = (ed.validate(score).get(m.number) or ("ok",))[0]
                old = (a.chord_group, b.chord_group, b.voice_no, b.beam_group)
                cg = a.chord_group if a.chord_group not in (-1, None) else \
                    max([getattr(e, "chord_group", -1) or -1 for e in m.elements] + [-1]) + 1
                a.chord_group = b.chord_group = cg
                b.voice_no, b.beam_group = a.voice_no, a.beam_group
                if st0 in good and (ed.validate(score).get(m.number) or ("",))[0] not in good:
                    a.chord_group, b.chord_group, b.voice_no, b.beam_group = old
                    continue
                n += 1
    return n


def find_nav_by_shape(gray, score, staff_groups):
    """마디 끝 바로 아래(0.3~5칸)의 'D.C.'·'D.S.'·'Fine'을 글꼴 모양으로 찾는다 — 가사 끝 글자와 닿을 듯 붙어 글자 인식이 한 낱말로
    읽지 못한 것(얼굴 찌푸리지 말아요 32마디). 반환 [{key, text, x0, x1, y, h}]."""
    from PIL import Image, ImageDraw
    from score.render import _font_times
    H, W = gray.shape[:2]
    ink = (gray < 140).astype(np.uint8)
    out = []
    ms = sorted(score.measures, key=lambda q: q.number)
    for i, m in enumerate(ms):
        bd = getattr(m, "_src_bounds", None)
        grp = (staff_groups or {}).get(m.system) or []
        last = i == len(ms) - 1
        if not bd or not grp or (getattr(m, "end_barline", "normal") in ("normal", "") and not last) \
                or any(v.get("kind", "").startswith(("dc", "ds", "fine")) for v in (getattr(m, "nav", None) or [])):
            continue
        ys = grp[-1]
        il = _il(ys)
        xe = min(bd[1], W)
        x0, x1 = int(max(0, xe - 6.5 * il)), int(min(W, xe + 1.5 * il))
        y0, y1 = int(min(H, ys[4] + 0.3 * il)), int(min(H, ys[4] + 5.5 * il))
        reg = ink[y0:y1, x0:x1].astype(np.float32)
        if reg.shape[0] < 1.5 * il or reg.shape[1] < 3 * il:
            continue
        best = (0.0,)
        for key, txt in (("dc", "D.C."), ("ds", "D.S."), ("fine", "Fine")):
            for face in ("times-i", "times-bi"):
                for hh in np.arange(1.2, 2.3, 0.1):
                    f = _font_times(200, face)
                    if f is None:
                        return []
                    b = f.getbbox(txt, anchor="ls")
                    f = _font_times(int(200 * hh * il / (b[3] - b[1])), face)
                    b = f.getbbox(txt, anchor="ls")
                    im = Image.new("L", (int(b[2] - b[0]) + 2, int(b[3] - b[1]) + 2), 0)
                    ImageDraw.Draw(im).text((1 - b[0], 1 - b[1]), txt, font=f, fill=255, anchor="ls")
                    t = (np.asarray(im) > 110).astype(np.float32)
                    if t.shape[0] >= reg.shape[0] or t.shape[1] >= reg.shape[1]:
                        continue
                    inter = cv2.matchTemplate(reg, t, cv2.TM_CCORR)
                    area = cv2.matchTemplate(reg, np.ones_like(t), cv2.TM_CCORR)
                    iou = inter / (t.sum() + area - inter + 1e-6)
                    _a, v, _b, (px, py) = cv2.minMaxLoc(iou)
                    if v > best[0]:
                        best = (float(v), key, txt, x0 + px, y0 + py, t.shape, face)
        if best[0] >= 0.62:
            _v, key, txt, px, py, (th, tw), face = best
            out.append({"key": key, "text": txt, "raw": txt, "face": face, "kind": "text", "x0": float(px + 1), "x1": float(px + tw - 1),
                        "y": float(py + th / 2.0), "h": float(th), "src": "shape"})
    return out


def staccato_to_fermata(score, gray, staff_groups):
    """늘임표의 활을 이음줄이 가로질러 점만 스타카토로 읽은 것(성가 177번 16마디) — 점 둘레에 늘임표 모양이 원본 잉크에 빠짐없이
    덮이면 늘임표로 바꾼다. 반환: 마디 번호들."""
    from . import brush
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if getattr(e, "fermata", False) or not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            hx, hy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
            for ar in list(e.articulations or []):
                if ar.get("kind") != "staccato" or ar.get("dx") is None or ar.get("dy") is None:
                    continue
                above = bool(ar.get("above"))
                cx, cy = hx + ar["dx"], hy + ar["dy"]
                best = (0.0,)
                for f in np.arange(0.8, 1.25, 0.05):
                    t = brush._template("\uE4C0" if above else "\uE4C1", 4 * il * float(f))
                    if t is None:
                        continue
                    t = np.asarray(t) > 0
                    th, tw = t.shape
                    for oy in np.arange(-0.35, 0.36, 0.07) * il:
                        for ox in np.arange(-0.15, 0.16, 0.05) * il:
                            x0 = int(round(cx + ox - tw / 2.0))
                            y0 = int(round((cy + 0.25 * il - th if above else cy - 0.25 * il) + oy))
                            if x0 < 0 or y0 < 0 or x0 + tw > W or y0 + th > H:
                                continue
                            r = (gray[y0:y0 + th, x0:x0 + tw] < 140).astype(np.uint8)
                            v = float((cv2.dilate(r, np.ones((3, 3), np.uint8))[t] > 0).mean())
                            if v > best[0]:
                                best = (v, x0 + tw / 2.0, y0 + th / 2.0, float(r[~t].mean()))
                if best[0] >= 0.92 and best[3] < 0.3:
                    e.articulations = [q for q in e.articulations if q is not ar]
                    e.fermata = True
                    e.ferm_src = (float(best[1] - hx), float(best[2] - hy), above)
                    out.append(m.number)
                    break
    return sorted(set(out))
