# -*- coding: utf-8 -*-
"""[v9.60] 원본 자리·모양을 더 재는 단계들 — 음악 내용은 바꾸지 않고(맨 앞 함수만 예외) 그릴 자리를 적어 둔다.

  drop_grace_beam_halves  꾸밈음 빔을 2분음표로 읽은 가짜 음 지우기(나의 태양 31마디)
  dots_from_ink           Audiveris가 자리를 주지 않은 점음표의 점 자리(잠보: 꼬리 옆으로 물러난 점)
  find_clef_eights        음자리표 위의 "(8)"(새싹들이다 리코더)
  find_ink_lyric_dashes   글자 층이 없는 가사 붙임표(경복궁타령)
  measure_volta_ends      볼타 꺾쇠의 오른쪽 끝·다리(산타 루치아)
  measure_tail_ts         줄 끝 예고 박자표의 가운데 x(중경고 교가)
  measure_brace           중괄호의 왼쪽 끝(그대를 사랑해)
"""
import cv2
import numpy as np

from .ink_check import _ccs, _find_stem


def _il(ys):
    return (ys[4] - ys[0]) / 4.0


def _no_staff(reg, ys, y0, il):
    """오선 줄 걷기: 줄 위아래가 비어 있는 열만 지운다."""
    r = reg.copy()
    k = max(1, int(round(0.09 * il)))
    for ly in ys:
        a, b = int(round(ly - y0)) - k, int(round(ly - y0)) + k
        if a <= 0 or b >= r.shape[0] - 1:
            continue
        free = (r[a - 1] == 0) & (r[b + 1] == 0)
        r[a:b + 1, free] = 0
    return r


def drop_grace_beam_halves(score, blobs, gray, staff_groups):
    """빔으로 묶인 작은 꾸밈음 둘의 '기둥 사이 빈칸'을 속 빈 머리로 읽은 가짜 2분음표를 지운다.
    조건: 2분음표의 기둥이 2.3칸보다 짧고, 그 기둥 바로 아래(또는 위)에 못 읽은 작은 머리가 있으며, 같은 마디에 못 읽은
    보통 크기 머리가 더 있을 때. 함께 붙은 셋잇단도 원본에 숫자 3이 없으면 푼다. 반환: 지운 마디 번호들."""
    from . import brush
    out = []
    H, W = gray.shape[:2]
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            if e.kind != "note" or e.duration_base != 2 or e.is_grace or not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            st = getattr(e, "src_stem", None)
            if not st or st[2] - st[1] >= 2.3 * il:
                continue
            hb = [b for b in blobs or [] if b.get("kind") in ("head", "dot") and b.get("measure") == m.number
                  and b.get("staff_no", 1) == e.staff_no]
            x, y, w, h = e.src_bbox
            foot = [b for b in hb if b["box"][2] - b["box"][0] < 0.9 * il and b["box"][3] - b["box"][1] < 0.86 * il
                    and x - 1.2 * il < (b["box"][0] + b["box"][2]) / 2.0 < x + w + 0.3 * il
                    and y + h * 0.5 < (b["box"][1] + b["box"][3]) / 2.0 < y + h + 2.2 * il]
            full = [b for b in hb if b.get("kind") == "head" and b["box"][2] - b["box"][0] >= 1.0 * il]
            if not foot or not full:
                continue
            m.elements.remove(e)
            score.arcs[:] = [a for a in score.arcs if a.start is not e and a.stop is not e]
            for b in foot:
                b["kind"], b["small"] = "head", True
                bx0, by0, bx1, by1 = [int(v) for v in b["box"]]          # 빔 상자에 잘린 머리를 제 크기로(기둥까지)
                r_ = (by0 + by1) // 2
                while bx1 < bx0 + 0.85 * il and bx1 < W and gray[r_, bx1] < 140:
                    bx1 += 1
                b["box"] = (bx0, by0, bx1, by1)
            mine = [q for q in m.elements if q.staff_no == e.staff_no and q.src_bbox]
            if any(q.in_triplet for q in mine):
                xa = int(max(0, min(q.src_bbox[0] for q in mine) - 0.4 * il))
                xb = int(min(W, max(b["box"][2] for b in full) + 0.6 * il))
                has3 = False
                for ya, yb in ((ys[0] - 4 * il, ys[0] + 0.2 * il), (ys[4] - 0.2 * il, ys[4] + 4 * il)):
                    r = gray[int(max(0, ya)):int(min(H, yb)), xa:xb] < 140
                    tp = brush.find_tuplet3(r, il) if r.size else None
                    has3 = has3 or bool(tp and tp[0] >= 0.85)
                if not has3:
                    for q in mine:
                        q.in_triplet, q.tup_actual, q.tup_normal = False, 3, 2
            out.append(m.number)
    return out


def dots_from_ink(score, gray, staff_groups):
    """점음표인데 원본 점 자리(dot_dx)를 모르는 음 — 머리 오른쪽 0.1~2.3칸의 외딴 둥근 점을 찾아 적는다. 반환: 수."""
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or not e.dotted or e.is_grace or not e.src_bbox or getattr(e, "dot_dx", None) is not None \
                    or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            x, y, w, h = e.src_bbox
            cy = y + h / 2.0
            x0, x1 = int(x + w + 0.1 * il), int(min(W, x + w + 2.6 * il))
            nxt = [o.src_bbox[0] for o in m.elements if o.src_bbox and o.staff_no == e.staff_no and o.src_bbox[0] > x + w + 0.2 * il]
            if nxt:
                x1 = min(x1, int(min(nxt) - 0.05 * il))
            y0, y1 = int(max(0, cy - 1.3 * il)), int(min(H, cy + 1.3 * il))
            if x1 - x0 < 0.4 * il:
                continue
            reg = _no_staff((gray[y0:y1, x0:x1] < 140).astype(np.uint8), ys, y0, il)
            nn, _l, st, cc = _ccs(reg, 8)
            c = [cc[j] for j in range(1, nn)
                 if 0.22 * il <= st[j][2] <= 0.6 * il and 0.22 * il <= st[j][3] <= 0.6 * il
                 and abs(int(st[j][2]) - int(st[j][3])) <= 0.16 * il and st[j][4] >= 0.62 * st[j][2] * st[j][3]
                 and st[j][0] > 0 and st[j][0] + st[j][2] < reg.shape[1]
                 and -0.8 * il <= y0 + cc[j][1] - cy <= 0.3 * il]
            if c:
                e.dot_dx = float(x0 + min(c, key=lambda q: q[0])[0] - (x + w / 2.0))
                n += 1
    return n


def find_clef_eights(score, gray, staff_groups):
    """줄 머리 높은음자리표 바로 위의 "(8)" — 마주 보는 괄호 둘 사이에 잉크가 있을 때만. 그리기만 한다."""
    hx = getattr(score, "header_x", None) or {}
    H, W = gray.shape[:2]
    first = {}
    for m in sorted(score.measures, key=lambda q: q.number):
        first.setdefault(m.system, m)
    n = 0
    for sid, m in first.items():
        grp = (staff_groups or {}).get(sid) or []
        for sn, ys in enumerate(grp, 1):
            cx = ((hx.get(sid) or {}).get(sn) or {}).get("clef")
            il = _il(ys)
            if cx is None or il < 8:
                continue
            x0, x1 = int(max(0, cx - 1.8 * il)), int(min(W, cx + 2.2 * il))
            y0, y1 = int(max(0, ys[0] - 3.8 * il)), int(ys[0] - 0.9 * il)
            if y1 - y0 < il:
                continue
            reg = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
            nn, lab, st, _c = _ccs(reg, 8)
            par = []
            for j in range(1, nn):
                bx, by, bw, bh, ar = (int(v) for v in st[j])
                if not (0.9 * il <= bh <= 1.9 * il and 0.15 * il <= bw <= 0.7 * il):
                    continue
                comp = lab[by:by + bh, bx:bx + bw] == j
                mid = [np.nonzero(comp[r])[0].mean() for r in range(int(bh * 0.4), int(bh * 0.6) + 1) if comp[r].any()]
                end = [np.nonzero(comp[r])[0].mean() for r in list(range(0, max(1, int(bh * 0.12)))) + list(range(int(bh * 0.88), bh))
                       if comp[r].any()]
                if mid and end:
                    par.append((bx, by, bw, bh, np.mean(mid) - np.mean(end)))
            par.sort()
            # 오른쪽 괄호는 음자리표·8과 붙어 한 덩어리가 되기 쉽다(새싹들이다) → 왼쪽 괄호를 반 바퀴 돌린(기울임 글꼴) 모양이 잉크에 덮이는지 본다
            for a in [q for q in par if q[4] < -0.05 * il]:
                if any(b[4] > 0.05 * il and 0.7 * il <= b[0] - a[0] <= 2.2 * il for b in par):
                    continue
                t = (reg[a[1]:a[1] + a[3], a[0]:a[0] + a[2]] > 0)[::-1, ::-1]
                fat = cv2.dilate(reg, np.ones((3, 3), np.uint8))
                best = (0.0, 0)
                for bx in range(a[0] + int(0.7 * il), min(a[0] + int(2.2 * il), reg.shape[1] - a[2])):
                    v = float((fat[a[1]:a[1] + a[3], bx:bx + a[2]][t] > 0).mean())
                    if v > best[0]:
                        best = (v, bx)
                if best[0] >= 0.9 and not reg[max(0, a[1] - int(0.5 * il)):a[1] - 1, a[0]:best[1] + a[2]].any():
                    par.append((best[1], a[1], a[2], a[3], -a[4]))
            par.sort()
            for a, b in zip(par, par[1:]):
                if a[4] < -0.05 * il and b[4] > 0.05 * il and abs(a[1] - b[1]) < 0.3 * il and 0.7 * il <= b[0] - a[0] <= 2.2 * il:
                    if reg[a[1]:a[1] + a[3], a[0] + a[2]:b[0]].mean() < 0.1:
                        continue
                    yt, yb = min(a[1], b[1]), max(a[1] + a[3], b[1] + b[3])
                    m.nav = list(getattr(m, "nav", None) or []) + [
                        {"kind": "clef8", "x": float(x0 + (a[0] + b[0] + b[2]) / 2.0), "y": float(y0 + (yt + yb) / 2.0),
                         "h": float(yb - yt), "hw": float(b[0] + b[2] - a[0]), "text": "(8)", "symbol_only": True}]
                    n += 1
                    break
    return n


def find_ink_lyric_dashes(score, gray, staff_groups, tokens):
    """글자 층이 없는(윤곽선으로 찍힌) 가사 줄의 붙임표 '—'. 보표 아래 2칸 넘게 떨어진 곳에 같은 높이로 셋 넘게 늘어선
    길이 0.7~2.6칸의 외딴 가로 막대만. 가사 글자 층이 있는 줄은 건너뛴다(그쪽이 이미 그린다)."""
    H, W = gray.shape[:2]
    has = {(t.get("line"), t.get("staff")) for t in tokens or []}
    by = {}
    for m in score.measures:
        by.setdefault(m.system, []).append(m)
    tops = sorted((ys[0], sid, sn) for sid, grp in (staff_groups or {}).items() for sn, ys in enumerate(grp, 1))
    n = 0
    for sid, grp in (staff_groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            if (sid, sn) in has or not by.get(sid):
                continue
            il = _il(ys)
            nxt = min((t[0] for t in tops if t[0] > ys[4]), default=H)
            y0, y1 = int(ys[4] + 1.8 * il), int(min(H, ys[4] + 9 * il, nxt - 2.5 * il))
            if il < 8 or y1 - y0 < il:
                continue
            nn, lab, st, cc = _ccs((gray[y0:y1] < 140).astype(np.uint8), 8)
            bars = [(int(st[j][0]), float(cc[j][1]), int(st[j][2]), int(st[j][3])) for j in range(1, nn)
                    if 0.7 * il <= st[j][2] <= 2.6 * il and st[j][3] <= 0.24 * il and st[j][4] >= 0.75 * st[j][2] * st[j][3]]
            for b in bars:
                row = [q for q in bars if abs(q[1] - b[1]) < 0.12 * il and abs(q[2] - b[2]) < 0.25 * il]
                if len(row) < 3:
                    continue
                xb, yb = b[0], int(round(b[1]))
                pad = gray[y0 + max(0, yb - int(0.6 * il)):y0 + yb + int(0.6 * il), max(0, xb - 2):xb + b[2] + 2] < 140
                if pad.sum() > 1.35 * b[2] * b[3]:                # 위아래에 다른 잉크(글자 획)
                    continue
                cx = b[0] + b[2] / 2.0
                m = next((q for q in by[sid] if getattr(q, "_src_bounds", None) and q._src_bounds[0] <= cx < q._src_bounds[1]),
                         None)
                if m is None or any(v.get("kind") == "lyric_dash" and abs(v["x"] - cx) < 0.5 * il
                                    and abs(v["y"] - y0 - b[1]) < il for v in (getattr(m, "nav", None) or [])):
                    continue
                m.nav = list(getattr(m, "nav", None) or []) + [
                    {"kind": "lyric_dash", "x": float(cx), "y": float(y0 + b[1]), "hw": float(b[2]),
                     "h": float(b[3] / 0.07), "symbol_only": True}]
                n += 1
    return n


def measure_volta_ends(score, gray, staff_groups):
    """볼타 꺾쇠의 가로선을 원본에서 따라가 끝 x와 오른쪽 다리가 있는지 적는다(measure.ending_end = (x, 닫힘)) — 볼타의 끝 마디에.
    도돌이로 끝나지 않는 볼타는 늘 열어 그려, 산타 루치아의 닫힌 다리가 빠졌다. 반환: 잰 수."""
    H, W = gray.shape[:2]
    ink = gray < 140
    ms = sorted(score.measures, key=lambda q: q.number)
    n, i = 0, 0
    while i < len(ms):
        m = ms[i]
        num = getattr(m, "ending", None)
        if not num:
            i += 1
            continue
        j = i
        while j + 1 < len(ms) and ms[j + 1].ending == num and ms[j + 1].system == m.system and ms[j].end_barline != "repeat_end":
            j += 1
        ys_src = getattr(m, "ending_ys", None)
        grp = (staff_groups or {}).get(m.system) or []
        b0, b1 = getattr(m, "_src_bounds", None), getattr(ms[j], "_src_bounds", None)
        if ys_src and grp and b0 and b1 and b1[1] < 1e8:
            il = _il(grp[0])
            y = int(round(ys_src[0]))
            xs = int(max(0, b0[0] + 1.5 * il))
            best = None
            for r in range(max(0, y - int(0.35 * il)), min(H, y + int(0.35 * il)) + 1):
                x, gap = xs, 0
                last = None
                while x < W and gap <= max(2, int(0.15 * il)):
                    if ink[r, x]:
                        last, gap = x, 0
                    else:
                        gap += 1
                    x += 1
                if last is not None and (best is None or last > best[0]):
                    best = (last, r)
            if best and best[0] - b1[1] > 1.6 * il:           # [v10.10] 선이 다음 마디들까지 이어진다(보고싶다 35마디·네버앤딩 27마디)
                k = j
                while k + 1 < len(ms) and ms[k + 1].system == m.system and not ms[k + 1].ending and ms[k].end_barline != "repeat_end" \
                        and getattr(ms[k + 1], "_src_bounds", None) and best[0] > ms[k + 1]._src_bounds[0] + 1.6 * il:
                    k += 1
                bk = ms[k]._src_bounds
                if k > j and bk[1] < 1e8 and abs(best[0] - bk[1]) <= 1.6 * il:
                    for q in ms[j + 1:k + 1]:
                        q.ending = num
                    j, b1 = k, bk
            if best and abs(best[0] - b1[1]) <= 1.6 * il:
                x, r = best
                col = ink[r + int(0.3 * il):r + int(1.2 * il), max(0, x - int(0.25 * il)):x + 2]
                closed = bool(col.size and col.all(axis=0).any())
                ms[j].ending_end = (float(x), closed)
                if closed:                                 # [v9.98] 오른쪽 다리 길이(왼쪽과 다를 수 있다)
                    cx_ = max(range(max(0, x - int(0.25 * il)), min(W, x + 2)), key=lambda c: int(ink[r:r + int(1.2 * il), c].sum()))
                    yl = r + int(0.5 * il)
                    while yl < min(H, r + 6.0 * il) and ink[yl, max(0, cx_ - 1):cx_ + 2].any():
                        yl += 1
                    if 1.0 * il <= yl - r <= 5.6 * il:
                        ms[j].ending_leg_r = float(yl - r)
                n += 1
        i = j + 1
    return n


def measure_tail_ts(score, gray, staff_groups):
    """줄 끝 마지막 마디선 뒤 예고 박자표의 가운데 x → header_x[줄][1]["tail_ts"]. 조표 예고가 함께 있으면 재지 않는다."""
    tails = getattr(score, "staff_tail", None) or {}
    ms = sorted(score.measures, key=lambda q: q.number)
    n = 0
    for sid, xe in tails.items():
        last = max((m for m in ms if m.system == sid), key=lambda q: q.number, default=None)
        nx = next((m for m in ms if last is not None and m.number == last.number + 1), None)
        grp = (staff_groups or {}).get(sid) or []
        bd = getattr(last, "_src_bounds", None) if last is not None else None
        if nx is None or not grp or not bd or bd[1] > 1e8 or not getattr(nx, "time_sig_change", None) \
                or getattr(nx, "key_change", None) is not None:
            continue
        ys = grp[0]
        il = _il(ys)
        if getattr(last, "ts_tail_g", None):
            continue                                         # [v10.02] 국악식 예고 박자표는 이미 쟀다
        x0, x1, y0 = int(bd[1] - 0.3 * il), int(min(gray.shape[1], xe + 0.5 * il)), int(ys[0] - 0.2 * il)
        reg = _no_staff((gray[y0:int(ys[4] + 0.2 * il), x0:x1] < 140).astype(np.uint8), ys, y0, il)
        if reg.size == 0:
            continue
        reg[:, reg.mean(axis=0) > 0.93] = 0                 # 마디선
        reg = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(2, int(0.14 * il)),) * 2, np.uint8))
        cols = np.nonzero(reg.any(axis=0))[0]
        if not len(cols):
            continue
        w = cols[-1] - cols[0] + 1
        if 0.9 * il <= w <= 2.6 * il:
            score.header_x = getattr(score, "header_x", None) or {}
            score.header_x.setdefault(sid, {}).setdefault(1, {})["tail_ts"] = float(x0 + (cols[0] + cols[-1]) / 2.0)
            n += 1
    return n


def measure_brace(score, gray, staff_groups, staff_left, staff_parts):
    """중괄호의 원본 왼쪽·오른쪽 끝 x → header_x[줄][위 보표]["brace_l"/"brace_r"]. 반환: 수."""
    parts = staff_parts or {}
    if getattr(score, "header_x", None) is None:
        score.header_x = {}
    H, W = gray.shape[:2]
    n = 0
    for sid, grp in (staff_groups or {}).items():
        pp = parts.get(sid) or [0] * len(grp)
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
                y0, y1 = int(grp[k][0]), int(min(H, grp[j][4] + 1))
                x0, x1 = int(max(0, xl - 2.8 * il)), int(max(0, xl - 0.12 * il))
                if x1 - x0 > 0.5 * il and y1 > y0:
                    nn, _l, st, _c = _ccs((gray[y0:y1, x0:x1] < 140).astype(np.uint8), 8)
                    c = [st[q] for q in range(1, nn) if st[q][3] >= 0.9 * (y1 - y0) and st[q][2] >= 0.4 * il]
                    if len(c) == 1 and c[0][0] > 0:
                        d = score.header_x.setdefault(sid, {}).setdefault(k + 1, {})
                        d["brace_l"], d["brace_r"] = float(x0 + c[0][0]), float(x0 + c[0][0] + c[0][2])
                        n += 1
            k = j + 1
    return n


def drop_false_triplets(score, blobs, img, staff_groups, up):
    """[v9.60] 원본에 숫자 3이 없는 셋잇단(첫사랑 4마디: 놓친 꼬리 탓에 넘친 박을 Audiveris가 셋잇단으로 맞춤) — 셋잇단을 풀고
    길이를 원본에서 다시 재어 박자에 꼭 맞을 때만 받는다. 반환: 고친 마디 번호들."""
    from . import brush
    from .ink_check import _gray, reread_voices
    gray = _gray(img, up)
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for sn, ys in enumerate(grp, 1):
            tr = [e for e in m.elements if e.staff_no == sn and e.in_triplet and not e.is_grace]
            if not tr or any(not e.src_bbox for e in tr):
                continue
            il = _il(ys)
            xa = int(max(0, min(e.src_bbox[0] for e in tr) - 0.5 * il))
            xb = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in tr) + 0.8 * il))
            has3 = False
            for ya, yb in ((ys[0] - 4.5 * il, ys[0] + 0.3 * il), (ys[4] - 0.3 * il, ys[4] + 4.5 * il)):
                r = gray[int(max(0, ya)):int(min(H, yb)), xa:xb] < 140
                tp = brush.find_tuplet3(r, il) if r.size else None
                has3 = has3 or bool(tp and tp[0] >= 0.66)
            if has3:
                continue
            saved = [(e, e.in_triplet, e.tup_actual, e.tup_normal) for e in tr]
            for e in tr:
                e.in_triplet, e.tup_actual, e.tup_normal = False, 3, 2
            if reread_voices(score, blobs, img, staff_groups, up, only=(m.number, sn)):
                out.append(m.number)
            else:
                for e, a, b, c in saved:
                    e.in_triplet, e.tup_actual, e.tup_normal = a, b, c
    return out


def split_bridged_arcs(score, gray, staff_groups):
    """이웃한 두 이음줄을 하나로 이어 읽은 곡선(강 건너 봄이 오듯 6마디) — 가운데에 잉크가 0.8칸 넘게 끊긴 곡선은 지운다
    (바로 뒤 recover_arcs_ink가 원본 잉크에서 둘을 따로 찾는다). 반환: 지운 수."""
    H, W = gray.shape[:2]
    sysof = {id(e): m.system for m in score.measures for e in m.elements}
    keep, n = [], 0
    for a in score.arcs:
        c = getattr(a, "src_curve", None)
        grp = (staff_groups or {}).get(sysof.get(id(a.start))) or []
        sn = getattr(a.start, "staff_no", 1) or 1
        if c is None or a.kind == "tie" or sn - 1 >= len(grp):
            keep.append(a)
            continue
        ys = grp[sn - 1]
        il = _il(ys)
        if any(abs(c[0] - q[0]) < 0.5 * il and abs(c[6] - q[2]) < 0.5 * il and abs(c[1] - q[1]) < 1.5 * il
               for q in getattr(score, "_split_arcs", None) or []):
            n += 1                                         # 앞에서 지운 것을 뒤 단계(.omr)가 되살린 것
            continue
        t = np.linspace(0, 1, max(20, int((c[6] - c[0]) / 2)))
        px = (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[2] + 3 * (1 - t) * t ** 2 * c[4] + t ** 3 * c[6]
        py = (1 - t) ** 3 * c[1] + 3 * (1 - t) ** 2 * t * c[3] + 3 * (1 - t) * t ** 2 * c[5] + t ** 3 * c[7]
        y0, y1 = int(max(0, py.min() - il)), int(min(H, py.max() + il))
        if y1 - y0 < il or c[6] - c[0] < 5 * il:
            keep.append(a)
            continue
        reg = _no_staff((gray[y0:y1] < 140).astype(np.uint8), ys, y0, il)
        r = max(2, int(0.4 * il))
        hit = [bool(reg[max(0, int(y - y0) - r):int(y - y0) + r + 1, min(W - 1, int(x))].any()) for x, y in zip(px, py)]
        near = [any(abs(y - ly) < 0.3 * il for ly in ys) for y in py]
        miss = 0
        for k in range(int(0.15 * len(t)), int(0.85 * len(t))):         # 오선에 걸친 구간까지 쳐도 2칸 넘게 빈 곳
            miss = miss + 1 if not hit[k] else 0
            if miss * (c[6] - c[0]) / len(t) > 2.0 * il:
                near = [False] * len(near)
                break
        lo, hi = int(0.2 * len(t)), int(0.8 * len(t))
        run = best = 0
        for k in range(lo, hi):
            run = run + 1 if not hit[k] and not near[k] else 0
            best = max(best, run)
        if best * (c[6] - c[0]) / len(t) > 0.8 * il and np.mean(hit[:lo]) > 0.7 and np.mean(hit[hi:]) > 0.7:
            score._split_arcs = (getattr(score, "_split_arcs", None) or []) + [(c[0], c[1], c[6])]
            n += 1
            continue
        keep.append(a)
    score.arcs[:] = keep
    return n


def check_compound_dynamics(score, gray, staff_groups):
    """겹 셈여림(sf·fp·mf…)의 한 글자만 원본에 있으면 그 글자로 고친다 — 그대를 사랑해 37마디 f(옆 코드 B♭의 ♭까지 sf로),
    첫사랑 p(fp로). 겹 글꼴 모양은 0.75도 덮이지 않고 한 글자는 0.92 넘게 덮일 때만. 반환: 고친 (마디, 앞, 뒤)."""
    from . import brush
    glyph = {"sf": "\uE536", "fp": "\uE534", "mf": "\uE52D", "mp": "\uE52C", "f": "\uE522", "p": "\uE520",
             "ff": "\uE52F", "pp": "\uE52B", "fff": "\uE530", "ppp": "\uE52A"}                 # [v9.98] 어머니 30마디 f를 ff로
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            d = getattr(e, "dynamic", None)
            if not d or d.get("key") not in ("sf", "fp", "ff", "pp", "fff", "ppp", "mf", "mp") or d.get("x") is None or d.get("y") is None or e.staff_no - 1 >= len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            x0, x1 = int(max(0, d["x"] - 2.6 * il)), int(min(W, d["x"] + 2.6 * il))
            y0, y1 = int(max(0, d["y"] - 2.8 * il)), int(min(H, d["y"] + 2.8 * il))
            ink = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
            fat = cv2.dilate(ink, np.ones((3, 3), np.uint8)).astype(np.float32)

            def best(key):
                r = (0.0, 0, 0)
                for f in np.arange(0.75, 1.3, 0.05):
                    t = brush._template(glyph[key], 4 * il * float(f))
                    if t is None or t.shape[0] >= fat.shape[0] or t.shape[1] >= fat.shape[1]:
                        continue
                    t = (np.asarray(t) > 0).astype(np.float32)
                    res = cv2.matchTemplate(fat, t, cv2.TM_CCORR) / t.sum()
                    # 글자 바깥도 비어 있어야 한다(가득 찬 잉크에 덮이는 것 거르기)
                    _a, v, _b, (px, py) = cv2.minMaxLoc(res)
                    box = ink[py:py + t.shape[0], px:px + t.shape[1]]
                    v = float(v) - max(0.0, float(box[t == 0].mean()) - 0.25)
                    if v > r[0]:
                        r = (v, px + t.shape[1] / 2.0, py + t.shape[0] / 2.0)
                return r
            both = best(d["key"])
            one = max(((best(k) + (k,)) for k in d["key"] if k in glyph), key=lambda q: q[0])
            if both[0] < 0.75 and one[0] >= 0.92:
                out.append((m.number, d["key"], one[3]))
                e.dynamic = dict(d, key=one[3], x=float(x0 + one[1]), y=float(y0 + one[2]))
    return out


def breaths_from_pdf(score, boxes, gray, staff_groups):
    """[v9.62] PDF 글자 층의 숨표(pdf_header.extract_breath_marks) 중 아직 없는 것을 앞 음에 붙이고, 숨표와 붙어 한 덩어리로
    남은 셈여림(성가 064번 13마디 f)을 그 옆에서 찾는다. 반환 (숨표 수, [(마디, 셈여림)])."""
    from . import brush
    H, W = gray.shape[:2]
    n, dyn = 0, []
    for x0, y0, x1, y1 in boxes or []:
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        best = None
        for sid, grp in (staff_groups or {}).items():
            for sn, ys in enumerate(grp, 1):
                il = _il(ys)
                if ys[0] - 5.0 * il <= cy <= ys[4] + 1.0 * il and (best is None or abs(ys[0] - cy) < best[0]):
                    best = (abs(ys[0] - cy), sid, sn, il)
        if best is None:
            continue
        _d, sid, sn, il = best
        notes = [(m, e, e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0)
                 for m in score.measures if m.system == sid for e in m.elements
                 if e.kind == "note" and e.src_bbox and e.staff_no == sn and not e.is_grace]
        have = any(a.get("kind") == "breath" and abs(hx + a["dx"] - cx) < 0.8 * il and abs(hy + a["dy"] - cy) < 1.2 * il
                   for _m, e, hx, hy in notes for a in (e.articulations or []))
        left = [t for t in notes if 0 < cx - t[2] <= 40.0 * il]
        if not have and left:
            _m, e, hx, hy = max(left, key=lambda t: t[2])
            if not any(a.get("kind") == "breath" for a in (e.articulations or [])):
                e.articulations = list(e.articulations or []) + [{"kind": "breath", "above": True, "dx": cx - hx, "dy": cy - hy}]
                n += 1
        # 숨표를 지운 자리에 붙어 있던 셈여림
        xa, xb = int(max(0, x0 - 0.3 * il)), int(min(W, x1 + 2.6 * il))
        ya, yb = int(max(0, y0 - 2.2 * il)), int(min(H, y1 + 0.6 * il))
        reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
        _k, lab, _s, _c = _ccs(reg, 8)
        ids = {int(v) for v in np.unique(lab[max(0, int(y0 - ya)):int(y1 - ya) + 1, max(0, int(x0 - xa)):int(x1 - xa) + 1]) if v}
        reg[max(0, int(y0 - ya) - 1):int(y1 - ya) + 2, max(0, int(x0 - xa) - 1):int(x1 - xa) + 2] = 0
        rest = np.isin(lab, list(ids)) & (reg > 0) if ids else None
        if rest is None or rest.sum() < 0.3 * il * il:
            continue
        k2, l2, s2, _c2 = _ccs(rest.astype(np.uint8), 8)
        j = max(range(1, k2), key=lambda q: s2[q][4], default=None)
        if j is None:
            continue
        bx, by, bw, bh = (int(v) for v in s2[j][:4])
        if not (1.2 * il <= bh <= 2.9 * il and 0.8 * il <= bw <= 2.6 * il) or bx + bw >= reg.shape[1] or by == 0:
            continue
        comp = l2[by:by + bh, bx:bx + bw] == j
        sc = {}
        for key, cp in (("f", "\uE522"), ("p", "\uE520"), ("mf", "\uE52D"), ("mp", "\uE52C")):
            for f in np.arange(0.75, 1.35, 0.05):
                t = brush._template(cp, 4 * il * float(f))
                if t is not None and 0.85 <= t.shape[0] / float(bh) <= 1.18:
                    sc[key] = max(sc.get(key, 0.0), float(brush._iou_centered(comp, t)))
        key = max(sc, key=sc.get) if sc else None
        if key is None or sc[key] < 0.6 or sorted(sc.values())[-1] - (sorted(sc.values())[-2] if len(sc) > 1 else 0) < 0.1:
            continue
        gx, gy = xa + bx + bw / 2.0, ya + by + bh / 2.0
        near = [t for t in notes if abs(t[2] - gx) < 2.5 * il]
        if not near or any(getattr(t[1], "dynamic", None) for t in near):
            continue
        m, e, _hx, _hy = min(near, key=lambda t: abs(t[2] - gx))
        e.dynamic = {"key": key, "x": float(gx), "y": float(gy), "auto": True}
        dyn.append((m.number, key))
    return n, dyn


def clear_unprinted_triplets(score, gray, staff_groups):
    """[v9.62] 박자가 없는 자유 리듬 마디에서, 원본에 숫자 3이 없는 셋잇단을 푼다(성가 225번 3마디: 같은 음 셋의 꼬리를
    셋잇단으로 읽음). 박자로 확인할 수 없으므로 숫자 모양만 본다. 반환: 마디 번호들."""
    from . import brush
    from score.model import tuplet_groups
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        if not getattr(m, "free_meter", False) and getattr(score, "time_sig_known", True):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        for els, _c in tuplet_groups(m.elements):
            els = [e for e in els if e.src_bbox]
            if not els or els[0].staff_no - 1 >= len(grp) or getattr(els[0], "tup_src", None):
                continue
            ys = grp[els[0].staff_no - 1]
            il = _il(ys)
            xa = int(max(0, min(e.src_bbox[0] for e in els) - 0.5 * il))
            xb = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in els) + 0.8 * il))
            sc = 0.0
            for ya, yb in ((ys[0] - 4.5 * il, ys[0] + 0.3 * il), (ys[4] - 0.3 * il, ys[4] + 4.5 * il)):
                r = gray[int(max(0, ya)):int(min(H, yb)), xa:xb] < 140
                tp = brush.find_tuplet3(r, il) if r.size else None
                sc = max(sc, tp[0] if tp else 0.0)
                # 괄호(가늘고 긴, 조금 기운 선)가 있으면 숫자를 못 알아본 것이다(성가 057번 10마디)
                if r.size:
                    lo = _no_staff(r.astype(np.uint8), ys, int(max(0, ya)), il)
                    nn, _l, st, _c2 = _ccs(lo, 8)
                    if any(st[j][2] >= 1.1 * il and st[j][3] <= 0.9 * il and st[j][4] <= 0.3 * il * st[j][2] for j in range(1, nn)):
                        sc = 1.0
            if sc >= 0.66:
                continue
            for e in els:
                e.in_triplet, e.tup_actual, e.tup_normal = False, 3, 2
            out.append(m.number)
    return sorted(set(out))


def add_printed_triplets(score, gray, staff_groups):
    """[v9.62] 원본에 '3'과 괄호가 찍혔는데 셋잇단으로 읽히지 않은 묶음(성가 057번 10마디: 두 묶음 중 하나만 읽고, 넘친 반 박을 마디
    길이를 4.5박으로 늘려 맞춤). 길이가 같은 이웃 세 음 위(아래) 가운데에 또렷한 3이 있고, 셋잇단으로 바꾸면 표기 박자에 꼭 맞을
    때만. 늘려 둔 마디 길이는 되돌린다. 반환: 마디 번호들."""
    from . import brush
    from score import editing as ed
    if not getattr(score, "time_sig_known", True):
        return []
    H, W = gray.shape[:2]
    out = []
    cur = (score.beats, score.beat_type)
    for m in sorted(score.measures, key=lambda q: q.number):
        if m.time_sig_change:
            cur = tuple(m.time_sig_change)
        nominal = 4.0 * cur[0] / cur[1]
        grp = (staff_groups or {}).get(m.system) or []
        if getattr(m, "free_meter", False) or len(grp) != 1:
            continue
        ys = grp[0]
        il = _il(ys)
        seq = sorted((e for e in m.elements if not e.is_grace), key=lambda e: e.src_x or 0)
        if len({e.voice_no for e in seq}) != 1 or any(not e.src_bbox or getattr(e, "chord_group", -1) not in (-1, None) for e in seq):
            continue
        total = sum(e.quarter_length() for e in seq)
        if total <= nominal + 1e-6:
            continue
        saved = [(e, e.in_triplet, e.tup_actual, e.tup_normal) for e in seq]
        i = 0
        while i + 2 < len(seq) and total > nominal + 1e-6:
            run = seq[i:i + 3]
            if any(e.in_triplet or e.kind != "note" or e.dotted for e in run) or len({e.duration_base for e in run}) != 1 \
                    or run[0].duration_base < 4:
                i += 1
                continue
            xa = int(max(0, run[0].src_bbox[0] - 0.4 * il))
            xb = int(min(W, run[2].src_bbox[0] + run[2].src_bbox[2] + 0.8 * il))
            ok = False
            for ya, yb in ((ys[0] - 5.0 * il, ys[0] - 0.1 * il), (ys[4] + 0.1 * il, ys[4] + 4.0 * il)):
                r = gray[int(max(0, ya)):int(min(H, yb)), xa:xb] < 140
                tp = brush.find_tuplet3(r, il) if r.size else None
                ok = ok or bool(tp and tp[0] >= 0.8 and abs(tp[1] - (xb - xa) / 2.0) <= 0.2 * (xb - xa))
            if not ok:
                i += 1
                continue
            for e in run:
                e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
            total = sum(e.quarter_length() for e in seq)
            i += 3
        if abs(total - nominal) < 1e-6:
            cap = m.target_capacity
            m.target_capacity = None
            if (ed.validate(score).get(m.number) or ("",))[0] in ("ok", "anacrusis", "time_change"):
                out.append(m.number)
                continue
            m.target_capacity = cap
        for e, a, b, c in saved:
            e.in_triplet, e.tup_actual, e.tup_normal = a, b, c
    return out


def _staff_at(staff_groups, y, up=6.0, dn=6.0):
    """y에 가장 가까운 보표 (줄, 보표 번호, 오선 y들, il) — 위 up칸·아래 dn칸 안."""
    best = None
    for sid, grp in (staff_groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            d = max(ys[0] - y, y - ys[4], 0.0)
            if ys[0] - up * il <= y <= ys[4] + dn * il and (best is None or d < best[0]):
                best = (d, sid, sn, ys, il)
    return best[1:] if best else None


def marks_from_pdf(score, glyphs, staff_groups, gray=None):
    """[v9.71] 악보 글꼴 글자로 찍힌 셋잇단 3의 자리, 빠진 늘임표, 숫자 박자표 옆에 하나 더 찍힌 C(pdf_header.extract_music_glyphs).
    그림에서 찾으면 코드 글자와 겹친 3(성가 474-1번 10마디)이나 바로 옆의 다른 획에 끌려간다. 반환: 고친 수."""
    from score.model import tuplet_groups
    n = 0
    threes = [g for g in glyphs or [] if g[0] == "s"]
    for m in score.measures:
        for els, _c in tuplet_groups(m.elements):
            els = [e for e in els if e.src_bbox]
            if len(els) < 2 or els[0].tup_actual != 3:
                continue
            w, h = els[0].src_bbox[2], els[0].src_bbox[3]
            xs = [e.src_bbox[0] + e.src_bbox[2] / 2.0 for e in els]
            ys = [e.src_bbox[1] + e.src_bbox[3] / 2.0 for e in els]
            cand = [((g[1] + g[3]) / 2.0, (g[2] + g[4]) / 2.0) for g in threes]
            cand = [c for c in cand if min(xs) - 0.3 * w <= c[0] <= max(xs) + 1.2 * w and min(ys) - 9 * h <= c[1] <= max(ys) + 9 * h]
            if len(cand) > 1:
                st = _staff_at(staff_groups, sum(ys) / len(ys))
                cand = [c for c in cand if st and (_staff_at(staff_groups, c[1]) or (None,))[0] == st[0]]
            if len(cand) == 1:
                els[0].tup_src = (float(cand[0][0] - sum(xs) / len(xs)), float(cand[0][1] - ys[0]))
                if gray is not None and getattr(els[0], "tup_slope", None) is None:
                    sl = _bracket_slope(gray, cand[0][0], cand[0][1], min(xs) - w, max(xs) + w, h)
                    if sl is not None:
                        els[0].tup_slope = sl
                n += 1
    for ch, x0, y0, x1, y1 in glyphs or []:
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if ch == "y":
            st = _staff_at(staff_groups, cy, 6.0, 0.0)
            if st is None:
                continue
            sid, sn, _ys, il = st
            near = [e for m in score.measures if m.system == sid for e in m.elements
                    if e.kind in ("note", "rest") and e.src_bbox and e.staff_no == sn and not e.is_grace
                    and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) <= 1.2 * il]
            if near and not any(e.fermata for e in near):
                e = min(near, key=lambda q: abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - cx))
                e.fermata = True
                e.ferm_src = (float(cx - (e.src_bbox[0] + e.src_bbox[2] / 2.0)),
                              float(cy - (e.src_bbox[1] + e.src_bbox[3] / 2.0)), True)
                n += 1
        elif ch in "RSTU":                                 # 셈여림(성가 259번 13마디 mf — 꼬리와 겹쳐 그림에서 못 읽음)
            key = {"R": "p", "S": "mp", "T": "mf", "U": "f"}[ch]
            st = _staff_at(staff_groups, cy, 5.0, 4.0)
            if st is None:
                continue
            sid, sn, _ys, il = st
            ns = [e for m in score.measures if m.system == sid for e in m.elements
                  if e.kind in ("note", "rest") and e.src_bbox and e.staff_no == sn and not e.is_grace]
            if any((e.dynamic or {}).get("x") is not None and abs(e.dynamic["x"] - cx) < 2.5 * il
                   and abs((e.dynamic.get("y") or cy) - cy) < 2.5 * il for e in ns):
                continue
            ns = [e for e in ns if not e.dynamic]
            if ns:
                e = min(ns, key=lambda q: abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - cx))
                if abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 4 * il:
                    e.dynamic = {"key": key, "x": float(cx), "y": float(cy), "auto": True}
                    n += 1
        elif ch == "D":
            st = _staff_at(staff_groups, cy, 0.0, 0.0)
            if st is None:
                continue
            for m in score.measures:
                tx, tp = getattr(m, "ts_src_x", None), getattr(m, "ts_printed", None)
                if m.system == st[0] and tx is not None and tp and tp[2] is None and 1.8 * st[3] < cx - tx < 6.0 * st[3]:
                    m.nav = list(getattr(m, "nav", None) or []) + [
                        {"kind": "src_common", "x": float(cx), "y": float(cy), "symbol_only": True}]
                    n += 1
    return n


def _bracket_slope(gray, cx, cy, xa, xb, il):
    """숫자 양옆의 가늘고 곧은 선(괄호)의 기울기 — 한쪽이 코드 글자와 붙었으면 다른 쪽만으로 잰다(성가 057번 6마디). 없으면 None."""
    H, W = gray.shape[:2]
    out = []
    for a, b in ((xa, cx - 0.7 * il), (cx + 0.7 * il, xb)):
        a, b = int(max(0, a)), int(min(W, b))
        y0, y1 = int(max(0, cy - 1.6 * il)), int(min(H, cy + 1.6 * il))
        if b - a < il or y1 - y0 < il:
            continue
        k, lab, st, _c = cv2.connectedComponentsWithStats((gray[y0:y1, a:b] < 140).astype(np.uint8), connectivity=8)
        for j in range(1, k):
            x, y, w, h, ar = (int(v) for v in st[j])
            if w < 1.2 * il or w < 0.5 * (b - a) or ar > 0.25 * il * w:
                continue
            if w >= 0.97 * (b - a) and h <= 0.2 * il:          # [v10.10] 창을 가로지르는 오선 줄(아름다운 이별: 오선에 걸친 비스듬한 괄호)
                continue
            c = lab[y:y + h, x:x + w] == j
            cnt = c.sum(axis=0)
            q = slice(int(0.05 * w), int(0.85 * w)) if a > cx else slice(int(0.15 * w), int(0.95 * w))    # 바깥 끝의 꺾인 다리는 뺀다
            xs = np.arange(w)[q]
            if (cnt[q] == 0).any():
                continue
            yc = ((c * np.arange(h)[:, None]).sum(axis=0) / np.maximum(1, cnt))[q]
            s, i = np.polyfit(xs, yc, 1)
            if np.abs(s * xs + i - yc).max() < 0.1 * il and abs(s) <= 0.6:
                out.append(float(s))
    if not out or max(out) - min(out) > 0.06:
        return None
    return sum(out) / len(out)


def signs_from_pdf(glyphs, staff_groups, signs):
    """[v9.71] 악보 글꼴 글자의 세뇨·코다 — 바로 위 빠르기말과 붙어 그림에서 놓친 것(성가 497번 1마디)."""
    out = list(signs or [])
    # [v10.10] 겹세뇨·겹코다: 글자로 찍힌 것은 하나하나가 제자리다 — 그림에서 뭉쳐 읽은 것은 버린다(아시나요 1마디·습관 10마디)
    mine = [((x0 + x1) / 2.0, (y0 + y1) / 2.0) for ch, x0, y0, x1, y1 in glyphs or [] if ch in ("x", "w")]
    if mine:
        ils = [(g[0][4] - g[0][0]) / 4.0 for g in staff_groups.values() if g]
        il_ = sum(ils) / max(1, len(ils))
        out = [s for s in out if not any(abs(s["x"] - a) < 2.6 * il_ and abs(s["y"] - b) < 2.6 * il_ for a, b in mine)]
    for ch, x0, y0, x1, y1 in glyphs or []:
        if ch not in ("x", "w"):
            continue
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        st = _staff_at(staff_groups, cy, 12.0, 0.0)      # [v10.30] 세 층으로 쌓은 세뇨(고해 3쪽)
        if st is None or any(abs(s["x"] - cx) < 0.5 * st[3] and abs(s["y"] - cy) < 0.5 * st[3] for s in out):
            continue
        out.append({"kind": "segno" if ch == "x" else "coda", "x": cx, "y": cy, "h": float(y1 - y0), "line": st[0], "score": 1.0, "exact": True})
    return out


def find_left_halves(score, gray, staff_groups):
    """[v9.71] 줄을 넘는 호의 '다음 줄 머리 반쪽'이 첫 음 앞에 짧게(1~4칸) 따로 찍혀 있는데 없다고 본 것(성가 277번 8마디:
    기둥 끝 아래, 307번 107마디: 조표 위). 첫 음 앞의 홀로 떨어진 활 모양 덩어리를 재어 그대로 그린다. 반환: 찾은 수."""
    H, W = gray.shape[:2]
    n = 0
    for a in score.arcs:
        if not a.stop or not a.stop.src_bbox:
            continue
        cb = getattr(a, "src_curve_b", None)               # 첫 음 오른쪽에 놓인 반쪽은 코드 글자 획을 잘못 잰 것(성가 307번)
        if not getattr(a, "no_half_b", False) and not (cb and cb[0] > a.stop.src_bbox[0] - 0.2 * a.stop.src_bbox[2]):
            continue
        m = next((q for q in score.measures if any(e is a.stop for e in q.elements)), None)
        grp = (staff_groups or {}).get(m.system) if m is not None else None
        if not grp or a.stop.staff_no - 1 >= len(grp):
            continue
        ys = grp[a.stop.staff_no - 1]
        il = _il(ys)
        bx, by, bw, bh = a.stop.src_bbox
        xa, xb = int(max(0, bx - 4.5 * il)), int(min(W, bx + bw + 0.3 * il))
        ya, yb = int(max(0, by - 6.0 * il)), int(min(H, by + bh + 6.0 * il))
        reg = _no_staff((gray[ya:yb, xa:xb] < 140).astype(np.uint8), ys, ya, il)
        hx0, hy0 = max(0, int(bx - xa) - 1), max(0, int(by - ya) - 1)
        reg[hy0:int(by + bh - ya) + 2, hx0:int(bx + bw - xa) + 2] = 0
        k, lab, st, _c = cv2.connectedComponentsWithStats(reg.astype(np.uint8), connectivity=8)
        best = None
        for j in range(1, k):
            x, y, w, h, ar = (int(v) for v in st[j])
            if not (0.9 * il <= w <= 4.2 * il and 0.2 * il <= h <= 1.8 * il) or x == 0 or y == 0 \
                    or not (-1.2 * il <= x + w + xa - bx <= bw + 0.3 * il):
                continue
            c = lab[y:y + h, x:x + w] == j
            cnt = c.sum(axis=0)
            if (cnt == 0).any() or np.percentile(cnt, 80) > 0.55 * il and np.median(cnt) > 0.4 * il:
                continue
            xs = np.arange(w)
            yc = (c * np.arange(h)[:, None]).sum(axis=0) / cnt
            runs = (np.diff(np.vstack([np.zeros(w), c.astype(int)]), axis=0) == 1).sum(axis=0)
            if (runs > 1).mean() > 0.4:                    # 한 획이어야 한다(글자·임시표 거르기 — 오선 부스러기는 봐준다)
                continue
            if (runs > 1).any():                           # 활 등(위로 굽으면 맨 위) 쪽 획만 남긴다
                top_ = np.array([np.nonzero(c[:, q])[0][0] for q in range(w)], float)
                bot_ = np.array([np.nonzero(c[:, q])[0][-1] for q in range(w)], float)
                one = runs == 1
                th = float(np.median(cnt[one])) if one.any() else 0.15 * il
                yc = np.where(one, yc, top_ + th / 2.0 if y + ya < by else bot_ - th / 2.0)
            cf = np.polyfit(xs, yc, 2)
            f = np.polyval(cf, xs)
            sag = np.polyval(cf, (w - 1) / 2.0) - (f[0] + f[-1]) / 2.0
            if np.percentile(np.abs(f - yc), 90) > 0.16 * il or abs(sag) < max(0.15 * il, 0.1 * w) or abs(f[-1] - f[0]) > 0.6 * w:
                continue
            up = sag < 0
            if (up and y + ya > by + bh) or (not up and y + h + ya < by):       # 위로 굽은 호는 음 위에, 아래로 굽은 호는 음 아래에
                continue
            # 오선 줄을 걷을 때 잘린 양 다리: 같은 활 모양 위에 잉크가 있는 데까지 늘린다
            lo, hi = 0, w - 1
            for sgn in (-1, 1):
                q = lo if sgn < 0 else hi
                while abs(q - (0 if sgn < 0 else w - 1)) < 0.9 * il:
                    v = int(round(float(np.polyval(cf, q + sgn)))) + y + ya
                    u = x + xa + q + sgn
                    if not (0 <= u < W and 2 <= v < H - 2) or (gray[v - 2:v + 3, u] >= 140).all():
                        break
                    q += sgn
                if sgn < 0:
                    lo = q
                else:
                    hi = q
            f = np.polyval(cf, np.arange(lo, hi + 1))
            sag = np.polyval(cf, (lo + hi) / 2.0) - (f[0] + f[-1]) / 2.0
            if best is None or w > best[0]:
                best = (hi - lo + 1, x + xa + lo, y + ya, f, sag, up)
        if best is None:
            continue
        w, x, y, f, sag, up = best
        y1, y2 = y + float(f[0]), y + float(f[-1])
        cy = (y1 + y2) / 2.0 + float(sag) * 4.0 / 3.0
        a.src_curve_b = (float(x), y1, x + 0.25 * w, cy, x + 0.75 * w, cy, float(x + w - 1), y2)
        a.no_half_b = False
        n += 1
    return n


def extend_cut_arcs(score, gray, staff_groups):
    """[v9.71] 코드 글자를 가로지르다 끊긴 긴 이음줄(성가 194번 38~41마디: 오른쪽 절반만 읽힘) — 잰 곡선의 끝에서 같은 활 모양을 따라
    잉크가 이어지면 끝까지 늘리고, 그 끝의 음에 잇는다. 반환: 늘린 수."""
    H, W = gray.shape[:2]
    by_sys = {}
    for m in score.measures:
        by_sys.setdefault(m.system, []).append(m)
    n = 0
    for a in list(score.arcs):
        c = getattr(a, "src_curve", None)
        if not c or not a.start or not a.stop or a.start.is_grace:
            continue
        sid = next((m.system for m in score.measures if any(e is a.start for e in m.elements)), None)
        grp = (staff_groups or {}).get(sid) or []
        sn = a.start.staff_no
        if sn - 1 >= len(grp):
            continue
        ys = grp[sn - 1]
        il = _il(ys)
        t = np.linspace(0, 1, 60)
        bx = (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[2] + 3 * (1 - t) * t ** 2 * c[4] + t ** 3 * c[6]
        by = (1 - t) ** 3 * c[1] + 3 * (1 - t) ** 2 * t * c[3] + 3 * (1 - t) * t ** 2 * c[5] + t ** 3 * c[7]
        if bx[-1] - bx[0] < 5 * il:                        # 짧은 조각의 활 모양은 멀리까지 믿을 수 없다
            continue
        ya, yb = int(max(0, min(by.min(), ys[0]) - 5 * il)), int(min(H, max(by.max(), ys[4]) + 5 * il))
        ink = _no_staff((gray[ya:yb] < 140).astype(np.uint8), ys, ya, il)
        notes = [e for m in by_sys[sid] for e in m.elements if e.kind == "note" and e.src_bbox and e.staff_no == sn and not e.is_grace]

        def runs(x, y):
            """(x, y) 둘레 0.35칸의 세로 토막: (가운데 y, 길이) 또는 None"""
            i, r = int(round(y)) - ya, int(round(0.35 * il))
            q = [k for k in range(max(0, i - r), min(ink.shape[0], i + r + 1)) if ink[k, x]]
            if not q:
                return None
            k = min(q, key=lambda v: abs(v - i))
            u = v = k
            while u > 0 and ink[u - 1, x]:
                u -= 1
            while v < ink.shape[0] - 1 and ink[v + 1, x]:
                v += 1
            return (u + v) / 2.0 + ya, v - u + 1
        # 곡선 위의 실제 잉크 가운데로 다시 잰다
        px, py = [], []
        for x, y in zip(np.arange(int(bx[0]) + 1, int(bx[-1]), 2), np.interp(np.arange(int(bx[0]) + 1, int(bx[-1]), 2), bx, by)):
            r = runs(int(x), y) if 0 <= x < W else None
            if r and r[1] <= 0.4 * il:
                px.append(float(x))
                py.append(r[0])
        if len(px) < 0.5 * (bx[-1] - bx[0]) / 2.0:
            continue
        for left in (True, False):
            qx, qy = list(px), list(py)
            x = int(bx[0]) if left else int(bx[-1])
            x_edge, step, thin, thick, gap, last = x, (-1 if left else 1), 0, 0, 0, x
            cf = np.polyfit(qx, qy, 2)
            while 0 < x + step < W - 1:
                x += step
                r = runs(x, float(np.polyval(cf, x)))
                if r is None:
                    gap += 1
                    if gap > 0.4 * il:
                        break
                    continue
                gap = 0
                last = x
                if r[1] <= 0.4 * il:
                    thin += 1
                    qx.append(float(x))
                    qy.append(r[0])
                    if thin % 6 == 0:
                        cf = np.polyfit(qx, qy, 2 if len(qx) < 80 else 3)
                else:
                    thick += 1
            ext = abs(last - x_edge)
            if ext < 3.0 * il or thin < 0.55 * ext:
                continue
            o = np.argsort(qx)
            gx, gy = np.array(qx)[o], np.array(qy)[o]
            cf = np.polyfit(gx, gy, 3)
            if np.percentile(np.abs(np.polyval(cf, gx) - gy), 90) > 0.14 * il:
                continue
            x1, x2 = (float(last), float(bx[-1])) if left else (float(bx[0]), float(last))
            f = lambda v: float(np.polyval(cf, v))
            sag = f((x1 + x2) / 2.0) - (f(x1) + f(x2)) / 2.0
            above = bool(getattr(a, "src_above", a.above))
            if (sag < 0) != above or abs(sag) < 0.3 * il:
                continue
            near = [e for e in notes if abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - last) <= 1.3 * il]
            other = a.stop if left else a.start
            if not near:
                continue
            e = min(near, key=lambda q: abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - last))
            if e is other or (e.src_bbox[0] >= other.src_bbox[0]) == left \
                    or any(q is not a and {id(q.start), id(q.stop)} == {id(e), id(other)} and q.kind == "slur" for q in score.arcs):
                continue
            if left:
                a.start = e
            else:
                a.stop = e
            a.kind = "slur"
            w = x2 - x1
            a.src_curve = (x1, f(x1), x1 + w / 3.0, (-5 * f(x1) + 18 * f(x1 + w / 3) - 9 * f(x1 + 2 * w / 3) + 2 * f(x2)) / 6.0,
                           x1 + 2 * w / 3.0, (2 * f(x1) - 9 * f(x1 + w / 3) + 18 * f(x1 + 2 * w / 3) - 5 * f(x2)) / 6.0, x2, f(x2))
            a.src_poly = None
            px, py, bx = list(gx), list(gy), np.array([x1, x2])
            n += 1
    return n


def retrace_tails(score, gray):
    """[v9.71] 긴 이음줄의 끝이 가파르게 휘면(성가 269번 2마디) 잰 꺾은선의 마지막 토막이 잉크에서 벗어난다. 잘 맞는 가운데에서
    출발해 바로 앞 모양대로 잉크를 따라가 끝부분만 다시 잰다. 반환: 고친 수."""
    H, W = gray.shape[:2]
    n = 0
    for a in score.arcs:
        p = getattr(a, "src_poly", None)
        if not p or len(p) < 12 or not a.start or not a.start.src_bbox:
            continue
        il = float(a.start.src_bbox[3])
        p = [(float(q[0]), float(q[1])) for q in p]
        if p[-1][0] - p[0][0] < 8 * il:
            continue

        def ink_y(x, y):
            i, r = int(round(y)), int(round(0.3 * il))
            col = gray[max(0, i - r):min(H, i + r + 1), int(x)] < 140
            k = np.nonzero(col)[0]
            if not len(k):
                return None
            k0 = int(k[np.argmin(np.abs(k - r))]) + max(0, i - r)
            u = v = k0
            while u > 0 and gray[u - 1, int(x)] < 140:
                u -= 1
            while v < H - 1 and gray[v + 1, int(x)] < 140:
                v += 1
            return (u + v) / 2.0 if v - u + 1 <= 0.4 * il else -1.0

        def off(q):
            r = ink_y(q[0], q[1]) if 0 <= q[0] < W else None
            return r is None or (r >= 0 and abs(r - q[1]) > 0.12 * il)
        for tail in (True, False):
            q = p if tail else p[::-1]
            k = max(6, len(q) // 6)
            bad = [i for i in range(len(q) - k, len(q) - 1) if off(q[i])]
            if len(bad) < 2:
                continue
            i0 = bad[0] - 2
            sgn = 1 if tail else -1
            pts = []
            for u, v in zip(q[:i0], q[1:i0 + 1]):          # 앞부분은 촘촘히
                if abs(q[i0][0] - u[0]) < 5 * il:
                    for x in range(int(u[0]), int(v[0]), sgn):
                        y = ink_y(x, u[1] + (v[1] - u[1]) * (x - u[0]) / (v[0] - u[0]))
                        if y is not None and y >= 0:
                            pts.append((x, y))
            if len(pts) < 2 * il:
                continue
            x, gap, new = pts[-1][0], 0, []
            while 0 < x + sgn < W - 1 and (x - q[-1][0]) * sgn < 1.2 * il:
                x += sgn
                w = pts[-int(3 * il):]
                y = float(np.polyval(np.polyfit([t[0] - x for t in w], [t[1] for t in w], 2), 0.0))
                r = ink_y(x, y)
                if r is None:
                    gap += 1
                    if gap > 0.35 * il:
                        break
                    continue
                gap = 0
                if r >= 0:
                    pts.append((x, r))
                    new.append((x, r))
            if len(new) < il or (q[-1][0] - new[-1][0]) * sgn > 0.8 * il:
                continue
            keep = [t for t in q[:i0] if (new[0][0] - t[0]) * sgn > 2]
            add = new[::max(2, int(0.3 * il))]
            if add[-1] != new[-1]:
                add.append(new[-1])
            q = keep + [(float(t[0]), float(t[1])) for t in add]
            p = q if tail else q[::-1]
            a.src_poly = p
            n += 1
    return n


def find_small_whole_notes(score, gray, staff_groups):
    """[v9.71] 작은 음표로 위 성부를 함께 적은 2부 악보에서, 큰 온음표 바로 위의 '작은 온음표'가 빠진 것(교과서 69133501 13·17마디).
    같은 보표에 작은 머리(0.6~0.85배) 음이 여럿 있을 때만, 온음표 하나뿐인 마디의 그 음 위아래에서 찾는다. 반환: 넣은 마디 번호들."""
    from . import brush
    from score.model import Element, _alter_map
    H, W = gray.shape[:2]
    big = {}
    for m in score.measures:
        for e in m.elements:
            if e.kind == "note" and e.src_bbox and not e.is_grace and e.duration_base > 1:
                big.setdefault(e.staff_no, []).append((e.src_bbox[2], e.voice_no))
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for sn in range(1, len(grp) + 1):
            ns = big.get(sn) or []
            if len(ns) < 8:
                continue
            w0 = float(np.percentile([w for w, _v in ns], 90))
            small = [v for w, v in ns if 0.55 * w0 <= w <= 0.85 * w0]
            if len(small) < max(4, 0.12 * len(ns)):
                continue
            els = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if len(els) != 1 or els[0].kind != "note" or els[0].duration_base != 1 or not els[0].src_bbox:
                continue
            a = els[0]
            ys = grp[sn - 1]
            il = _il(ys)
            t = brush._template("\uE0A2", 4 * il * 0.75)
            if t is None:
                continue
            t = t.astype(np.float32)
            bx, by, bw, bh = a.src_bbox
            xa, xb = int(max(0, bx - 0.5 * il)), int(min(W, bx + bw + 0.3 * il))
            ya, yb = int(max(0, by - 5.0 * il)), int(min(H, by + 0.25 * bh))
            if yb - ya <= t.shape[0] or xb - xa <= t.shape[1]:
                continue
            reg = _no_staff((gray[ya:yb, xa:xb] < 140).astype(np.uint8), ys, ya, il).astype(np.float32)
            _a, v, _b, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED))
            if v < 0.62:                                   # 아래 큰 온음표와 맞닿아 있어 닮은 정도가 낮다(0.67~0.68)
                continue
            gx, gy = xa + px, ya + py
            pos = (gy + t.shape[0] / 2.0 - ys[0]) / (il / 2.0)
            if abs(pos - round(pos)) > 0.35 or abs(gx - bx) > 0.5 * il:
                continue
            # 음높이: 같은 마디의 큰 온음표와의 거리로 센다(음자리표를 따로 알 필요가 없다)
            step_no = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
            dia = a.octave * 7 + step_no[a.step] - int(round((gy + t.shape[0] / 2.0 - (by + bh / 2.0)) / (il / 2.0)))
            step = "CDEFGAB"[dia % 7]
            vo = max(set(small), key=small.count)
            if vo == a.voice_no:
                a.voice_no = 1 if vo != 1 else 2
            el = Element(kind="note", duration_base=1, dotted=False, step=step, octave=dia // 7,
                         alter=_alter_map(score.key_at(m.number)).get(step, 0),
                         src_bbox=(int(gx), int(gy), int(t.shape[1]), int(t.shape[0])), src_x=int(gx), staff_no=sn, voice_no=vo, synthetic=True)
            el.auto_added = True
            m.elements.append(el)
            out.append(m.number)
    return out


def place_uncurved_ties(score, gray, staff_groups):
    """[v9.71] 이어졌다는 것만 알고 원본 곡선 자리를 모르는 이웃 음 사이의 짧은 호(교과서 69133501 2·11마디: 작은 음 사이 붙임줄이
    꼬리와 엇갈려 못 잼)를, 두 머리 사이에서 활 모양을 대어 보아 잉크가 끝까지 받쳐 주는 자리에 놓는다. 반환: 놓은 수."""
    H, W = gray.shape[:2]
    n = 0
    where = {id(e): m for m in score.measures for e in m.elements}
    twin = set()                                           # 다른 호와 같은 곡선을 받은 것 — 곡선에서 더 먼 음에 걸린 쪽을 다시 찾는다
    cv = [a for a in score.arcs if getattr(a, "src_curve", None) and a.start and a.start.src_bbox]
    for i, a in enumerate(cv):
        for b in cv[i + 1:]:
            if a.start is not b.start and max(abs(p - q) for p, q in zip(a.src_curve, b.src_curve)) < 0.8 * a.start.src_bbox[3]:
                far = lambda t: abs(t.start.src_bbox[1] + t.start.src_bbox[3] / 2.0 - t.src_curve[1])
                twin.add(id(a if far(a) > far(b) else b))
    for a in score.arcs:
        if (getattr(a, "src_curve", None) and id(a) not in twin) or getattr(a, "src_poly", None) or getattr(a, "src_curve_a", None) \
                or not a.start or not a.stop or not a.start.src_bbox or not a.stop.src_bbox:
            continue
        ma, mb = where.get(id(a.start)), where.get(id(a.stop))
        if ma is None or mb is None or ma.system != mb.system or a.start.staff_no != a.stop.staff_no:
            continue
        grp = (staff_groups or {}).get(ma.system) or []
        if a.start.staff_no - 1 >= len(grp):
            continue
        ys = grp[a.start.staff_no - 1]
        il = _il(ys)
        ax, ay, aw, ah = a.start.src_bbox
        bx, by, bw, bh = a.stop.src_bbox
        if not 0.8 * il < bx - ax < 9 * il:
            continue
        xa, xb = int(max(0, ax)), int(min(W, bx + bw))
        ya, yb = int(max(0, min(ay, by) - 2.6 * il)), int(min(H, max(ay + ah, by + bh) + 2.6 * il))
        ink = _no_staff((gray[ya:yb, xa:xb] < 140).astype(np.uint8), ys, ya, il)
        fat = cv2.dilate(ink, np.ones((3, 1), np.uint8))
        d = int(round(0.36 * il))
        best = None
        T = np.linspace(0, 1, 32)
        bow = 4 * T * (1 - T)
        for up in (True, False):
            ed = min(ay, by) if up else max(ay + ah, by + bh)
            s = -1 if up else 1
            for x1 in np.arange(ax + 0.4 * aw, ax + 1.5 * aw, 0.12 * il):
                for x2 in np.arange(bx - 0.5 * bw, bx + 0.8 * bw, 0.12 * il):
                    if x2 - x1 < 0.7 * il:
                        continue
                    X = np.clip(np.round(x1 + (x2 - x1) * T - xa).astype(int), 0, ink.shape[1] - 1)
                    for g in np.arange(-0.2, 1.3, 0.1):
                        for sag in np.arange(0.25, 0.95, 0.1):
                            Y = np.round(ed + s * il * (g + sag * bow) - ya).astype(int)
                            if Y.min() - d < 0 or Y.max() + d >= ink.shape[0]:
                                continue
                            c = fat[Y, X].mean()
                            if c < 0.93:
                                continue
                            e = max(ink[Y - d, X].mean(), ink[Y + d, X].mean())
                            if e > 0.3:
                                continue
                            if id(a) in twin and abs(ed + s * il * g - a.src_curve[1]) < 0.8 * il:
                                continue                   # 이미 다른 호의 자리
                            v = c - 0.5 * e + 0.04 * (x2 - x1) / il
                            if best is None or v > best[0]:
                                best = (v, x1, x2, ed + s * il * g, sag * il * s, up)
        if best is None:
            continue
        _v, x1, x2, y, sg, up = best
        w = x2 - x1
        cy = y + sg * 4.0 / 3.0
        a.src_curve = (float(x1), float(y), float(x1 + 0.25 * w), float(cy), float(x2 - 0.25 * w), float(cy), float(x2), float(y))
        a.src_above, a.above = up, up
        n += 1
    return n


def measure_tenutos(score, gray, staff_groups):
    """[v9.71] 오선 줄 바로 옆에 찍힌 테누토(—)의 높이를 줄로 잘못 잰 것(109120cd 16마디: 둘째 칸의 — 을 맨 윗줄 위에 그림) —
    오선을 걷은 잉크에서 가까운 가로 막대를 다시 재어 그 자리로 옮긴다. 반환: 옮긴 수."""
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            for a in e.articulations or []:
                if a.get("kind") != "tenuto" or a.get("dx") is None or a.get("dy") is None:
                    continue
                hx, hy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
                cx, cy = hx + a["dx"], hy + a["dy"]
                if min(abs(cy - y) for y in ys) > 0.2 * il:           # 줄 위로 잰 것만 의심한다
                    continue
                xa, xb = int(max(0, cx - 1.3 * il)), int(min(W, cx + 1.3 * il))
                ya, yb = int(max(0, cy - 0.9 * il)), int(min(H, cy + 0.9 * il))
                k, _l, st, _c = cv2.connectedComponentsWithStats(
                    _no_staff((gray[ya:yb, xa:xb] < 140).astype(np.uint8), ys, ya, il), connectivity=8)
                q = [(abs(st[j][1] + st[j][3] / 2.0 + ya - cy), j) for j in range(1, k)
                     if 0.8 * il <= st[j][2] <= 1.8 * il and st[j][3] <= 0.35 * il and st[j][4] >= 0.7 * st[j][2] * st[j][3]
                     and st[j][0] > 0 and st[j][0] + st[j][2] < xb - xa]
                if not q:
                    continue
                d, j = min(q)
                if d > 0.12 * il:
                    a["dx"] = float(xa + st[j][0] + st[j][2] / 2.0 - hx)
                    a["dy"] = float(ya + st[j][1] + st[j][3] / 2.0 - hy)
                    n += 1
    return n


def drop_unprinted_accidentals(score, gray, staff_groups):
    """[v9.71] 원본에 찍혀 있지 않은 임시표가 음에 붙은 것(교과서 3438e0d1 9마디: E♮ 뒤의 E에 ♭을 만들어 음까지 반음 내려감).
    임시표 자리를 모르고(acc_dx 없음) 머리 왼쪽이 깨끗이 비어 있으면 지우고, 같은 마디의 앞선 임시표나 조표를 따른다. 반환: 마디 번호들."""
    from score.model import _alter_map
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        if abs(score.key_at(m.number) or 0) >= 6:          # 조표를 잘못 읽은 타악기 악보(Sorry Sorry)일 수 있어 조표를 따르지 않는다
            continue
        for e in m.elements:
            if e.kind != "note" or not e.accidental or e.is_grace or not e.src_bbox or getattr(e, "acc_dx", None) is not None \
                    or getattr(e, "acc_recovered", None) or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            x0, y0, w, h = e.src_bbox
            cy = y0 + h / 2.0
            # [v9.98] 바로 앞의 쉼표·앞 박의 음은 짝이 아니다(나무의 노래 9마디: 쉼표 왼쪽을 보고 '임시표가 있다'고 여김)
            mates = [o.src_bbox[0] for o in m.elements if o.src_bbox and o.kind == "note" and abs(o.src_bbox[0] - x0) < 1.2 * w]
            xe = min(mates)                                # 2도로 비킨 화음 머리의 왼쪽까지
            xa, xb = int(max(0, xe - 1.3 * il)), int(xe - 0.15 * il)      # 어떤 임시표든 이 창 가운데에 잉크가 있다
            ya, yb = int(max(0, cy - 1.6 * il)), int(min(H, cy + 1.6 * il))
            if xb - xa < 0.5 * il or yb - ya < 0.5 * il:
                continue
            y2, y3 = int(max(0, ya - il)), int(min(H, yb + il))
            r = _no_staff((gray[y2:y3, xa:xb] < 140).astype(np.uint8), ys, y2, il)[ya - y2:yb - y2]
            for o in m.elements:                           # 앞 음의 머리·기둥은 임시표가 아니다
                if o is not e and o.src_bbox:
                    ox, oy, ow, oh = o.src_bbox
                    r[max(0, int(oy - ya) - 2):max(0, int(oy + oh - ya) + 3), max(0, int(ox - xa) - 2):max(0, int(ox + ow - xa) + 3)] = 0
                    if getattr(o, "src_stem", None):
                        r[:, max(0, int(o.src_stem[0] - xa) - 3):max(0, int(o.src_stem[0] - xa) + 4)] = 0
            k, _l, st, _c = cv2.connectedComponentsWithStats(r.astype(np.uint8), connectivity=8)
            if any(st[j][3] >= 1.0 * il for j in range(1, k)):       # 임시표는 모두 키가 크다(이음줄·점은 낮다)
                continue
            prev = [o for o in m.elements if o.kind == "note" and o is not e and o.src_bbox and o.staff_no == e.staff_no and o.step == e.step
                    and o.octave == e.octave and o.accidental and o.src_bbox[0] < x0 - 0.5 * w]
            e.accidental = None
            e.alter = max(prev, key=lambda o: o.src_bbox[0]).alter if prev else _alter_map(score.key_at(m.number)).get(e.step, 0)
            out.append(m.number)
    return out


def drop_flag_graces(score, staff_groups):
    """[v9.71] 꼬리 달린 음의 기둥 바로 옆 꼬리 획을 꾸밈음으로 읽은 것(10월의 어느 멋진 날에 34마디 F4)을 지운다. 진짜 꾸밈음의
    머리는 다른 음의 기둥에 맞닿지 않는다. 반환: 마디 번호들."""
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in [q for q in m.elements if q.is_grace and q.kind == "note" and q.src_bbox]:
            if e.staff_no - 1 >= len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            x0, cy = e.src_bbox[0], e.src_bbox[1] + e.src_bbox[3] / 2.0
            for o in m.elements:
                st = getattr(o, "src_stem", None)
                if o is e or o.is_grace or o.kind != "note" or o.staff_no != e.staff_no or not st or not o.src_bbox \
                        or o.duration_base < 8 or o.beam_group not in (-1, None):
                    continue
                if -0.2 * il <= x0 - st[0] <= 0.35 * il and st[1] + 0.2 * il < cy < st[2] - 0.2 * il \
                        and abs(cy - (o.src_bbox[1] + o.src_bbox[3] / 2.0)) > 0.9 * il:
                    m.elements.remove(e)
                    score.arcs[:] = [a for a in score.arcs if a.start is not e and a.stop is not e]
                    out.append(m.number)
                    break
    return out


def split_slur_into_ties(score, gray, staff_groups):
    """[v9.72] 같은 높이의 음들을 하나씩 이은 붙임줄 여럿을 긴 이음줄 하나로 읽은 것(콩털이 사랑 콩 40마디: 셋을 하나로) — 이웃한 음마다
    활 모양이 또렷이 있으면 붙임줄로 나눈다. 반환: 나눈 마디 번호들."""
    from types import SimpleNamespace
    from score.model import Arc
    where = {id(e): m for m in score.measures for e in m.elements}
    out = []
    for a in list(score.arcs):
        if a.kind == "tie" or not getattr(a, "src_curve", None) or not a.start or not a.stop or not a.start.src_bbox or not a.stop.src_bbox:
            continue
        ma, mb = where.get(id(a.start)), where.get(id(a.stop))
        if ma is None or mb is None or ma.system != mb.system or (a.start.step, a.start.octave) != (a.stop.step, a.stop.octave):
            continue
        seq = sorted((e for m in score.measures if m.system == ma.system for e in m.elements
                      if e.src_bbox and not e.is_grace and e.staff_no == a.start.staff_no and e.voice_no == a.start.voice_no
                      and a.start.src_bbox[0] <= e.src_bbox[0] <= a.stop.src_bbox[0]), key=lambda e: e.src_bbox[0])
        if len(seq) < 3 or seq[0] is not a.start or seq[-1] is not a.stop or any(
                e.kind != "note" or e.chord_group not in (-1, None) or (e.step, e.octave, e.alter or 0)
                != (a.start.step, a.start.octave, a.start.alter or 0) for e in seq):
            continue
        ties = [Arc(start=p, stop=q, kind="tie", above=True) for p, q in zip(seq, seq[1:])
                if not any(o.kind == "tie" and o.start is p and o.stop is q for o in score.arcs)]
        if not ties or place_uncurved_ties(SimpleNamespace(measures=score.measures, arcs=ties), gray, staff_groups) != len(ties):
            continue
        for t in ties:
            t.auto_added = True
            t.start.tie_start = t.stop.tie_stop = True
        score.arcs[:] = [o for o in score.arcs if o is not a] + ties
        out.append(ma.number)
    return out


def find_fall_strokes(score, gray, staff_groups):
    """[v9.72] 음(·점) 바로 뒤에 홀로 찍힌 '굵게 시작해 가늘게 아래로 떨어지는' 획 — 외치듯 내리는 소리·퇴성(이어도 사나 10마디).
    원본 윤곽 그대로 그 음에 붙인다. 반환: 붙인 마디 번호들."""
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or not e.src_bbox or e.duration_base > 4 or e.staff_no - 1 >= len(grp) \
                    or any(a.get("kind") in ("toeseong", "chuseong", "yoseong") for a in (e.articulations or [])):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            x0, y0, w, h = e.src_bbox
            cx, cy = x0 + w / 2.0, y0 + h / 2.0
            xa, xb = int(x0 + w + 0.1 * il), int(min(W, x0 + w + 3.2 * il))
            ya, yb = int(max(0, cy - 1.4 * il)), int(min(H, cy + 2.6 * il))
            if xb - xa < il or yb - ya < 2 * il:
                continue
            raw = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            r = cv2.morphologyEx(_no_staff(raw, ys, ya, il), cv2.MORPH_CLOSE, np.ones((max(3, int(0.25 * il)), 3), np.uint8))
            k, lab, st, _c = cv2.connectedComponentsWithStats(r, connectivity=8)
            for j in range(1, k):
                bx, by, bw, bh, ar = (int(v) for v in st[j])
                if not (0.45 * il <= bw <= 1.2 * il and 1.1 * il <= bh <= 2.2 * il) or bx == 0 or by == 0 \
                        or bx + bw >= xb - xa or by + bh >= yb - ya or abs(by + ya - cy) > 0.6 * il or ar > 0.4 * bw * bh:
                    continue
                c = lab[by:by + bh, bx:bx + bw] == j
                rows = [np.nonzero(q)[0] for q in c]
                if any(len(q) == 0 for q in rows):
                    continue
                mid = np.array([q.mean() for q in rows])
                wid = np.array([q[-1] - q[0] + 1 for q in rows], float)
                t = max(2, bh // 4)
                # 왼쪽 위에서 시작해 오른쪽으로 휘며 내려가고, 아래로 갈수록 가늘다
                if mid[-t:].mean() - mid[:t].mean() < 0.3 * il or (np.diff(mid[::t]) < -0.12 * il).any() or wid[-t:].mean() > 0.6 * wid[:2 * t].max():
                    continue
                mask = np.zeros(raw.shape, bool)
                mask[by:by + bh, bx:bx + bw] = cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                cs, _h = cv2.findContours((raw & mask).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                poly = [[(float(p[0][0] + xa - cx), float(p[0][1] + ya - cy)) for p in q] for q in cs if len(q) >= 6]
                if not poly:
                    continue
                e.articulations = list(e.articulations or []) + [
                    {"kind": "toeseong", "above": False, "dx": bx + bw / 2.0 + xa - cx, "dy": by + bh / 2.0 + ya - cy, "poly": poly, "w": float(bw)}]
                out.append(m.number)
                break
    return out


def _outline(raw, mask, dx, dy):
    """raw(0/1) 중 mask 안 잉크의 바깥 윤곽들 — (dx, dy)를 더한 좌표."""
    m = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    cs, _h = cv2.findContours(raw & m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [[(float(p[0][0] + dx), float(p[0][1] + dy)) for p in q] for q in cs if len(q) >= 6]


def _arc_points(score):
    """지금 그려질 호의 점들 [(xs, ys)]."""
    t = np.linspace(0, 1, 40)
    out = []
    for a in score.arcs:
        if getattr(a, "src_poly", None):
            out.append((np.array([p[0] for p in a.src_poly], float), np.array([p[1] for p in a.src_poly], float)))
            continue
        for nm in ("src_curve", "src_curve_a", "src_curve_b"):
            c = getattr(a, nm, None)
            if c:
                out.append(((1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[2] + 3 * (1 - t) * t ** 2 * c[4] + t ** 3 * c[6],
                            (1 - t) ** 3 * c[1] + 3 * (1 - t) ** 2 * t * c[3] + 3 * (1 - t) * t ** 2 * c[5] + t ** 3 * c[7]))
    return out


def find_scoops(score, gray, staff_groups):
    """[v9.72] 음 머리의 왼쪽 위에서 아래로 감아 들어오는 짧은 호('(' 모양) — 꾸밈음에서 본음으로 가는 짧은 이음줄이나 밀어 올려 부르는
    표시(진도아리랑 3마디·편수대엽 2마디·경복궁타령 5마디). 너무 가팔라 보통 이음줄 찾기에 걸리지 않는다. 이미 그려진 호가 덮지 않는 것만
    원본 윤곽 그대로 그 음에 붙인다. 반환: 마디 번호들."""
    H, W = gray.shape[:2]
    arcs = _arc_points(score)
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or not e.src_bbox or e.staff_no - 1 >= len(grp) \
                    or any(a.get("kind") == "orn_shape" for a in (e.articulations or [])):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            x0, y0, w, h = e.src_bbox
            cx, cy = x0 + w / 2.0, y0 + h / 2.0
            xa, xb = int(max(0, x0 - 1.8 * il)), int(min(W, x0 + 1.1 * w))
            ya, yb = int(max(0, cy - 2.1 * il)), int(min(H, cy + 1.8 * il))
            if xb - xa < il or yb - ya < 2 * il:
                continue
            raw = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            r = _no_staff(raw, ys, ya, il)
            for o in m.elements:                           # 머리·기둥은 뺀다
                if o.src_bbox:
                    ox, oy, ow, oh = o.src_bbox
                    r[max(0, int(oy - ya) - 1):max(0, int(oy + oh - ya) + 2), max(0, int(ox - xa) - 1):max(0, int(ox + ow - xa) + 2)] = 0
                if getattr(o, "src_stem", None):
                    sx = int(o.src_stem[0] - xa)
                    r[max(0, int(o.src_stem[1] - ya)):max(0, int(o.src_stem[2] - ya) + 1), max(0, sx - 2):max(0, sx + 3)] = 0
            r = cv2.morphologyEx(r, cv2.MORPH_CLOSE, np.ones((max(3, int(0.22 * il)), 3), np.uint8))
            k, lab, st, _c = cv2.connectedComponentsWithStats(r, connectivity=8)
            for j in range(1, k):
                bx, by, bw, bh, ar = (int(v) for v in st[j])
                if not (0.8 * il <= bw <= 1.9 * il and 0.8 * il <= bh <= 2.4 * il) or ar > 0.42 * bw * bh \
                        or bx == 0 or by == 0 or bx + bw >= xb - xa or by + bh >= yb - ya:
                    continue
                gx, gy = bx + xa, by + ya
                if not (x0 - 1.6 * il <= gx <= x0 - 0.45 * il and x0 - 0.25 * il <= gx + bw <= x0 + w and cy - 0.2 * il <= gy + bh <= cy + 1.6 * il
                        and gy <= cy + 0.4 * il):
                    continue
                c = lab[by:by + bh, bx:bx + bw] == j
                cols = [np.nonzero(c[:, q])[0] for q in range(bw)]
                rows = [np.nonzero(c[q])[0] for q in range(bh)]
                if any(len(q) == 0 for q in cols) or any(len(q) == 0 for q in rows):
                    continue
                # 왼쪽 변은 위에서 아래로, 밑변은 오른쪽으로 — 시작(위)은 왼쪽 3분의 1, 끝(오른쪽)은 아래 절반
                top_x = rows[0].mean() / bw
                end_y = cols[-1].mean() / bh
                low_x = rows[-1].mean() / bw
                if top_x > 0.45 or end_y < 0.5 or not 0.25 < low_x < 0.95:
                    continue
                # 휘어 있다: 시작–끝 직선보다 왼쪽 아래로 부르다
                mx = int(0.35 * bw)
                if cols[mx].mean() < (mx / float(bw)) * cols[-1].mean() + 0.12 * bh:
                    continue
                yy, xx = np.nonzero(c)
                px, py = xx + gx, yy + gy
                cov = np.zeros(len(px), bool)
                for qx, qy in arcs:
                    if qx.max() < gx - il or qx.min() > gx + bw + il:
                        continue
                    fx = np.interp(np.linspace(0, 1, 120), np.linspace(0, 1, len(qx)), qx)
                    fy = np.interp(np.linspace(0, 1, 120), np.linspace(0, 1, len(qy)), qy)
                    cov |= (np.hypot(px[:, None] - fx[None], py[:, None] - fy[None]).min(axis=1) < 0.22 * il)
                if cov.mean() > 0.75:
                    continue
                mask = np.zeros(raw.shape, bool)
                mask[by:by + bh, bx:bx + bw] = c
                poly = _outline(raw, mask, xa - cx, ya - cy)
                if poly:
                    e.articulations = list(e.articulations or []) + [
                        {"kind": "orn_shape", "above": False, "dx": gx + bw / 2.0 - cx, "dy": gy + bh / 2.0 - cy, "poly": poly, "w": float(bw)}]
                    out.append(m.number)
                    break
    return out


def find_hooked_waves(score, gray, staff_groups):
    """[v9.72] 'C'처럼 크게 감고 시작해 물결로 이어지는 요성(진도아리랑: 가사 바로 위) — 감는 고리 때문에 물결선 찾기에 걸리지 않는다.
    오선 아래에서 물결을 찾고 바로 왼쪽의 고리까지 한 윤곽으로 그 위의 음에 붙인다. 반환: 마디 번호들."""
    H, W = gray.shape[:2]
    out = []
    for sid, grp in (staff_groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            ns = [(m, e) for m in score.measures if m.system == sid for e in m.elements
                  if e.kind == "note" and e.src_bbox and e.staff_no == sn and not e.is_grace]
            if not ns:
                continue
            low = max(e.src_bbox[1] + e.src_bbox[3] for _m, e in ns)       # [v10.03] 덧줄 아래 음의 요성은 더 아래에 있다(농부가 2마디)
            ya, yb = int(ys[4] + 0.4 * il), int(min(H, max(ys[4] + 5.0 * il, low + 3.8 * il)))
            if yb - ya < 2 * il:
                continue
            raw = (gray[ya:yb] < 140).astype(np.uint8)
            k, lab, st, _c = cv2.connectedComponentsWithStats(raw, connectivity=8)
            for j in range(1, k):
                x, y, w, h, ar = (int(v) for v in st[j])
                if not (3.0 * il <= w <= 14 * il and 0.5 * il <= h <= 2.0 * il) or ar > 0.45 * w * h or y == 0 or y + h >= yb - ya:
                    continue
                c = lab[y:y + h, x:x + w] == j
                cnt = c.sum(axis=0)
                if (cnt == 0).any():
                    continue
                mid = (c * np.arange(h)[:, None]).sum(axis=0) / cnt
                tail = mid[int(min(1.6 * il, 0.4 * w)):]       # 고리 뒤쪽만
                if len(tail) < 1.6 * il:
                    continue
                s = np.convolve(tail, np.ones(3) / 3.0, mode="valid")
                turns, d, ext = 0, 0, s[0]
                hy = 0.12 * il
                for v in s:
                    if d >= 0 and v > ext:
                        ext = v
                        d = 1
                    elif d <= 0 and v < ext:
                        ext = v
                        d = -1
                    elif d > 0 and ext - v > hy:
                        turns, d, ext = turns + 1, -1, v
                    elif d < 0 and v - ext > hy:
                        turns, d, ext = turns + 1, 1, v
                hook = np.nonzero(c[:, :int(1.4 * il)].any(axis=1))[0]
                hooked = hook[-1] - hook[0] >= 1.35 * np.ptp(tail)      # 짧은 물결(두 번)은 앞에 큰 고리가 또렷할 때만
                if turns < (4 if hooked else 6) or np.ptp(tail) > 1.1 * il:
                    continue
                near = [t for t in ns if x - 1.4 * il <= t[1].src_bbox[0] + t[1].src_bbox[2] / 2.0 <= x + 2.6 * il]
                if not near:
                    continue
                m, e = min(near, key=lambda t: abs(t[1].src_bbox[0] + t[1].src_bbox[2] / 2.0 - x - 0.6 * il))
                old = [a for a in (e.articulations or []) if a.get("kind") == "yoseong"]
                hy_ = e.src_bbox[1] + e.src_bbox[3] / 2.0       # 이음줄 토막까지 묶어 잰 것은 버리고 다시 잰다(진도아리랑 5마디)
                if any(0.7 * w <= (a.get("w") or 0) <= 1.12 * w and abs(hy_ + (a.get("dy") or 0) - (ya + y + h / 2.0)) < 0.4 * il for a in old):
                    continue
                e.articulations = [a for a in (e.articulations or []) if a not in old]      # 고리 조각만 붙어 있던 것
                cx, cy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
                xl, xr = max(0, x - 2), min(W, x + w + 2)
                poly = _outline(raw[:, xl:xr].copy(), lab[:, xl:xr] == j, xl - cx, ya - cy)
                if poly:
                    e.articulations = list(e.articulations or []) + [
                        {"kind": "yoseong", "above": False, "dx": x + w / 2.0 - cx, "dy": ya + y + h / 2.0 - cy, "poly": poly, "w": float(w)}]
                    out.append(m.number)
    return out


def mark_stemless(score, gray, staff_groups):
    """[v9.72] 원본에 기둥 없이 머리만 찍힌 4분·2분음표(진도아리랑 3마디) — 머리 양옆에 세로줄이 전혀 없으면 no_stem을 적는다. 반환: 수."""
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or e.duration_base not in (2, 4) or not e.src_bbox or getattr(e, "src_stem", None) \
                    or e.chord_group not in (-1, None) or e.beam_group not in (-1, None) or e.staff_no - 1 >= len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            x0, y0, w, h = e.src_bbox
            r = (gray[int(max(0, y0 - 2.4 * il)):int(min(H, y0 + h + 2.4 * il)), int(max(0, x0 - 0.35 * il)):int(min(W, x0 + w + 0.35 * il))] < 140)
            best = 0
            for q in range(r.shape[1]):
                run = 0
                for v in r[:, q]:
                    run = run + 1 if v else 0
                    best = max(best, run)
            if best < 1.6 * il:
                e.no_stem = True
                n += 1
    return n


def drop_word_sigimsae(score, staff_groups):
    """[v9.73] 가사 글자를 요성(물결선)·악센트로 읽은 것(천 개의 바람이 되어 62마디 '죠') — 국악 악보가 아니고 곡 전체에 시김새가
    그것 하나뿐인데 폭이 2.3칸도 안 되면 지운다. 같은 자리에 겹쳐 붙은 다른 표시도 함께 지운다. 반환: 마디 번호들."""
    kinds = ("yoseong", "toeseong", "chuseong", "orn_shape")
    all_ = [(m, e, a) for m in score.measures for e in m.elements for a in (e.articulations or []) if a.get("kind") in kinds]
    if len(all_) != 1 or getattr(score, "janggu_boxes", None) or getattr(score, "_gugak_boxes", None):
        return []
    m, e, a = all_[0]
    grp = (staff_groups or {}).get(m.system) or []
    if a.get("kind") != "yoseong" or e.staff_no - 1 >= len(grp) or not e.src_bbox:
        return []
    ys = grp[e.staff_no - 1]
    il = _il(ys)
    y = e.src_bbox[1] + e.src_bbox[3] / 2.0 + (a.get("dy") or 0)
    if (a.get("w") or 0) >= 2.3 * il or y < ys[4] + 1.0 * il:
        return []
    e.articulations = [q for q in e.articulations if q is not a and not (
        q.get("dx") is not None and q.get("dy") is not None and abs(q["dx"] - a["dx"]) < 1.2 * il and abs(q["dy"] - a["dy"]) < 1.0 * il)]
    return [m.number]


def find_tip_staccatos(score, gray, staff_groups):
    """[v9.73] 아래 기둥 끝(꼬리 바로 밑)·위 기둥 끝에 찍힌 스타카토를 놓친 것(사냥꾼의 합창 8마디) — 곡에 스타카토가 이미 여럿이고
    같은 마디에도 있을 때만, 기둥 끝 둘레의 홀로 된 둥근 점을 붙인다. 반환: 붙인 수."""
    H, W = gray.shape[:2]
    has = lambda e: any(a.get("kind") == "staccato" for a in (e.articulations or []))
    if sum(has(e) for m in score.measures for e in m.elements) < 4:
        return 0
    n = 0
    for i, m in enumerate(score.measures):
        grp = (staff_groups or {}).get(m.system) or []
        near = [q for q in score.measures[max(0, i - 1):i + 2] if q.system == m.system]
        for e in m.elements:
            st = getattr(e, "src_stem", None)
            if e.kind != "note" or e.is_grace or not st or not e.src_bbox or has(e) or e.staff_no - 1 >= len(grp):
                continue
            if not any(has(o) and o.staff_no == e.staff_no for q in near for o in q.elements):
                continue
            il = _il(grp[e.staff_no - 1])
            x0, y0, w, h = e.src_bbox
            cx, cy = x0 + w / 2.0, y0 + h / 2.0
            dn = st[2] > y0 + h + 0.5 * il
            ty = st[2] if dn else st[1]
            xa, xb = int(max(0, x0 - 0.6 * il)), int(min(W, x0 + w + 0.6 * il))
            ya, yb = int(max(0, ty - 0.9 * il)), int(min(H, ty + 1.4 * il)) if dn else int(min(H, ty + 0.9 * il))
            if not dn:
                ya = int(max(0, ty - 1.4 * il))
            k, _l, s, _c = cv2.connectedComponentsWithStats((gray[ya:yb, xa:xb] < 140).astype(np.uint8), connectivity=8)
            q = []
            for j in range(1, k):
                bx, by, bw, bh, ar = (int(v) for v in s[j])
                if not (0.25 * il <= bw <= 0.6 * il and abs(bw - bh) <= 0.15 * il and ar >= 0.65 * bw * bh) or bx == 0 or by == 0 \
                        or bx + bw >= xb - xa or by + bh >= yb - ya:
                    continue
                px, py = xa + bx + bw / 2.0, ya + by + bh / 2.0
                if abs(px - cx) <= 0.35 * il and (py > ty - 0.5 * il if dn else py < ty + 0.5 * il):
                    q.append((px, py))
            if len(q) == 1:
                e.articulations = list(e.articulations or []) + [
                    {"kind": "staccato", "above": not dn, "dx": q[0][0] - cx, "dy": q[0][1] - cy}]
                n += 1
    return n


_LETTERS = {}


def _like_letter(c):
    """잉크 조각이 기울어진 명조(코드 이름 글꼴)의 D·P·R·F·B와 얼마나 닮았나(0~1)."""
    from . import brush
    from PIL import Image, ImageDraw
    from score.render import _font_times
    if not _LETTERS:
        for face in ("times-bi", "times-i"):
            f = _font_times(200, face)
            for ch in "DPRFB" if f is not None else "":
                im = Image.new("L", (320, 320), 0)
                ImageDraw.Draw(im).text((60, 240), ch, font=f, fill=255, anchor="ls")
                t = brush._trim(np.array(im) > 127)
                if t is not None:
                    _LETTERS[face, ch] = t.astype(np.uint8)
    best = 0.0
    h, w = c.shape[:2]
    for t in _LETTERS.values():
        if 0.72 <= (w / float(h)) / (t.shape[1] / float(t.shape[0])) <= 1.35:
            v = cv2.resize(t, (max(2, int(round(t.shape[1] * h / float(t.shape[0])))), h), interpolation=cv2.INTER_AREA) > 0
            best = max(best, float(brush._iou_centered(c, v)))
    return best


def drop_false_dynamics(score, gray, staff_groups):
    """[v10.0] Audiveris가 글자를 셈여림으로 읽은 것(라쿠카라차 25마디 코드 F를 p로, 라틴말 가사 'fru'의 f)을 지운다. 진짜 f·p는 글꼴 모양과
    0.9 넘게 닮았고 이런 것은 0.61 아래였다. 기둥 등에 붙어 큰 덩어리가 된 것은 건드리지 않는다. 반환: [(마디, 기호)]."""
    from . import brush
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            d = e.dynamic
            if not isinstance(d, dict) or not d.get("auto") or d.get("key") not in ("f", "p") or d.get("x") is None or d.get("y") is None \
                    or e.staff_no - 1 >= len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            r = int(3.2 * il)
            x0, y0 = int(max(0, d["x"] - r)), int(max(0, d["y"] - r))
            ink = (gray[y0:int(min(H, d["y"] + r)), x0:int(min(W, d["x"] + r))] < 140).astype(np.uint8)
            if ink.size == 0:
                continue
            _k, lab, st, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
            cx, cy, q = int(d["x"]) - x0, int(d["y"]) - y0, int(0.8 * il)
            win = lab[max(0, cy - q):cy + q, max(0, cx - q):cx + q]
            if not (win > 0).any():
                continue
            j = int(np.bincount(win[win > 0]).argmax())
            x, y, w, h = (int(v) for v in st[j][:4])
            if w > 2.4 * il or h > 2.7 * il or w < 0.4 * il or h < 0.9 * il or min(x, y, ink.shape[1] - x - w, ink.shape[0] - y - h) <= 0:
                continue
            if brush.match_templates(lab[y:y + h, x:x + w] == j, il).get("dyn:" + d["key"], 0.0) < 0.65:
                out.append((m.number, d["key"]))
                e.dynamic = None
    return out


def letter_dynamics(score, header_items=None):
    """코드 이름이나 악보 안 글자 위에 겹쳐 넣은 자동 셈여림 [(마디, 음)] — 글자를 셈여림으로 잘못 읽은 것."""
    box = []
    for m in score.measures:
        for e in m.elements:
            hm = getattr(e, "harmony", None)
            if hm and hm.get("x") is not None and hm.get("y") is not None:
                w, h = hm.get("bw") or 0, hm.get("bh") or 0
                if w and h:
                    box.append((hm["x"] - w / 2.0, hm["y"] - h / 2.0, hm["x"] + w / 2.0, hm["y"] + h / 2.0))
    for it in header_items or []:
        if it.get("x0") is not None and it.get("y") is not None and it.get("h"):
            box.append((it["x0"], it["y"] - it["h"] / 2.0, it.get("x1", it["x0"]), it["y"] + it["h"] / 2.0))
    out = []
    for m in score.measures:
        for e in m.elements:
            d = e.dynamic
            if isinstance(d, dict) and d.get("auto") and d.get("x") is not None and d.get("y") is not None \
                    and any(x0 <= d["x"] <= x1 and y0 <= d["y"] <= y1 for x0, y0, x1, y1 in box):
                out.append((m, e))
    return out


def find_plain_dynamics(score, gray, staff_groups):
    """[v9.73] 오선 바로 위·아래에 홀로 찍힌 f·p·mf·mp를 놓친 것(사냥꾼의 합창 18마디 f). 둘레에 글자가 없고 글꼴 모양과 또렷이
    닮은 것만 넣는다. 반환: [(마디, 기호)]."""
    from . import brush
    H, W = gray.shape[:2]
    out = []
    for sid, grp in (staff_groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            ns = [(m, e, e.src_bbox[0] + e.src_bbox[2] / 2.0) for m in score.measures if m.system == sid for e in m.elements
                  if e.kind in ("note", "rest") and e.src_bbox and e.staff_no == sn and not e.is_grace]
            if len(ns) < 2:
                continue
            xl, xr = min(t[2] for t in ns) - 5.0 * il, max(t[2] for t in ns) + 1.5 * il
            for ya, yb in ((ys[0] - 4.6 * il, ys[0] - 0.1 * il), (ys[4] + 0.1 * il, ys[4] + 4.6 * il)):
                ya, yb = int(max(0, ya)), int(min(H, yb))
                if yb - ya < 2 * il:
                    continue
                k, lab, st, _c = cv2.connectedComponentsWithStats((gray[ya:yb] < 140).astype(np.uint8), connectivity=8)
                one = [(j,) for j in range(1, k)]
                # [v9.98] m과 f가 떨어져 찍힌 mf(나무의 노래 7마디): 붙어 선 두 조각도 하나로 본다
                sz = [j for j in range(1, k) if 0.6 * il <= st[j][3] <= 2.9 * il and 0.6 * il <= st[j][2] <= 2.6 * il]
                two = [(p_, q_) for p_ in sz for q_ in sz if p_ != q_ and st[p_][0] < st[q_][0]
                       and -0.7 * il <= st[q_][0] - st[p_][0] - st[p_][2] <= 0.3 * il and st[p_][1] < st[q_][1] + st[q_][3] and st[q_][1] < st[p_][1] + st[p_][3]]
                for js in two + one:
                    j = js[0]
                    bx, by = min(int(st[q][0]) for q in js), min(int(st[q][1]) for q in js)
                    bw, bh = max(int(st[q][0] + st[q][2]) for q in js) - bx, max(int(st[q][1] + st[q][3]) for q in js) - by
                    ar = sum(int(st[q][4]) for q in js)
                    if not (1.2 * il <= bh <= 2.9 * il and 0.8 * il <= bw <= 3.6 * il) or by == 0 or by + bh >= yb - ya \
                            or not xl <= bx + bw / 2.0 <= xr or ar > 0.6 * bw * bh:
                        continue
                    c = np.isin(lab[by:by + bh, bx:bx + bw], js)
                    sc = {}
                    for key, cp in (("f", "\uE522"), ("p", "\uE520"), ("mf", "\uE52D"), ("mp", "\uE52C"), ("ff", "\uE52F"), ("pp", "\uE52B")):
                        for f in np.arange(0.75, 1.35, 0.05):
                            t = brush._template(cp, 4 * il * float(f))
                            if t is not None and 0.88 <= t.shape[0] / float(bh) <= 1.14 and 0.8 <= t.shape[1] / float(bw) <= 1.25:
                                sc[key] = max(sc.get(key, 0.0), float(brush._iou_centered(c, t)))
                    if len(js) == 2:
                        sc = {q: v for q, v in sc.items() if len(q) == 2}
                    if not sc:
                        continue
                    key = max(sc, key=sc.get)
                    rest = sorted(sc.values())
                    if sc[key] < 0.7 or (len(rest) > 1 and rest[-1] - rest[-2] < 0.1):
                        continue
                    if key == "p" and _like_letter(c) >= sc[key] - 0.04:      # [v10.0] 기울어진 코드 글자 D·P·F(성가 225·094·430번)
                        continue
                    # 둘레(좌우 1.6칸, 같은 높이)에 글자가 있으면 낱말의 한 글자다
                    x0, x1 = bx - 1.6 * il, bx + bw + 1.6 * il
                    # [v9.98] 두 글자짜리(mp·mf…)는 모양이 또렷하면 옆에 코드 이름·숨표가 붙어 있어도 받는다(나무의 노래 7마디, 라쿠카라차 1마디)
                    near = [q for q in range(1, k) if q not in js and st[q][0] < bx + bw + 0.6 * il and st[q][0] + st[q][2] > bx - 0.6 * il
                            and 0.35 * il <= st[q][3] <= 3 * il and st[q][1] < by + bh - 0.2 * il and st[q][1] + st[q][3] > by + 0.2 * il]
                    alone = all(brush.match_templates(lab[st[q][1]:st[q][1] + st[q][3], st[q][0]:st[q][0] + st[q][2]] == q, il).get("breath", 0) >= 0.85
                                for q in near)                       # 낱말(appassionato의 pp)은 양옆에 글자가 붙어 있다
                    if not (len(key) == 2 and sc[key] >= 0.74 and alone) and any(q != j and st[q][0] < x1 and st[q][0] + st[q][2] > x0 and st[q][3] >= 0.35 * il and st[q][3] <= 3 * il
                           and st[q][1] < by + bh - 0.2 * il and st[q][1] + st[q][3] > by + 0.2 * il for q in range(1, k)):
                        continue
                    gx, gy = bx + bw / 2.0, ya + by + bh / 2.0
                    if any(isinstance(e.dynamic, dict) and e.dynamic.get("x") is not None and abs(e.dynamic["x"] - gx) < 3 * il
                           and abs((e.dynamic.get("y") or gy) - gy) < 3 * il for m in score.measures for e in m.elements if e.dynamic):
                        continue
                    m, e, hx = min(ns, key=lambda t: abs(t[2] - gx))
                    if abs(hx - gx) > (5 if len(key) == 2 else 3) * il or e.dynamic:
                        continue
                    e.dynamic = {"key": key, "x": float(gx), "y": float(gy), "auto": True}
                    out.append((m.number, key))
    return out


def add_opposite_voice(score, gray, staff_groups):
    """[v9.73] 두 성부 악보에서 한 성부 음만 읽고 같은 자리의 다른 성부 음을 놓친 것(사냥꾼의 합창): 머리 하나에 위·아래 기둥이 다 있는 것
    (18마디 D4)과, 바로 위아래에 제 기둥을 가진 머리가 따로 있는 것(26마디 G4 밑의 C4). 꼬리·점이 같은 것만 다른 성부로 넣고,
    그 마디의 박자 상태가 나빠지면 되돌린다. 반환: 마디 번호들."""
    import copy
    from types import SimpleNamespace
    from . import ink_check as ik
    from score import editing as ed
    from score.model import _alter_map
    H, W = gray.shape[:2]
    cnt = {}
    for m in score.measures:
        for sn in {e.staff_no for e in m.elements}:
            vs = {e.voice_no for e in m.elements if e.staff_no == sn and e.kind == "note"}
            t = cnt.setdefault(sn, [0, 0, []])
            t[0] += 1
            t[1] += len(vs) >= 2
            t[2] += list(vs)
    good = ("ok", "anacrusis", "time_change")
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for a in list(m.elements):
            sn = a.staff_no
            if a.kind != "note" or a.is_grace or a.duration_base not in (2, 4, 8, 16) or not a.src_bbox or sn - 1 >= len(grp) \
                    or a.chord_group not in (-1, None) or a.beam_group not in (-1, None) or getattr(a, "in_triplet", False):
                continue
            t = cnt.get(sn)
            if not t or t[1] < 3 or t[1] < 0.3 * t[0]:         # 두 성부로 적은 보표에서만
                continue
            il = _il(grp[sn - 1])
            x0, y0, w, h = a.src_bbox
            cx, cy = x0 + w / 2.0, y0 + h / 2.0
            if any(o is not a and o.staff_no == sn and o.src_bbox and abs(o.src_bbox[0] + o.src_bbox[2] / 2.0 - cx) < 1.3 * w for o in m.elements):
                continue
            up = ik._ink_stem_probe(gray, a.src_bbox, il, sn)
            if up is None:
                continue

            def stem(box, want_up):
                """box 머리에서 want_up 쪽으로만 뻗은 기둥 (x, y0, y1)"""
                bx, by, bw, bh = box
                best = None
                for x in range(int(bx + bw - 0.35 * il) if want_up else int(bx - 0.2 * il), int(bx + bw + 0.2 * il) if want_up else int(bx + 0.35 * il) + 1):
                    if not 1 <= x < W - 1:
                        continue
                    y, miss, d = int(by + bh / 2.0), 0, (-1 if want_up else 1)
                    end = y
                    while 0 <= y < H and miss <= 2:
                        if gray[y, x - 1:x + 2].min() < 140:
                            end, miss = y, 0
                        else:
                            miss += 1
                        y += d
                    ln = abs(end - (by + bh / 2.0))
                    if best is None or ln > best[0]:
                        best = (ln, x, end)
                if best is None or not 2.4 * il <= best[0] <= 5.5 * il:
                    return None
                return (float(best[1]), float(best[2]), float(by + bh / 2.0)) if want_up else (float(best[1]), float(by + bh / 2.0), float(best[2]))
            s_up, s_dn = stem(a.src_bbox, True), stem(a.src_bbox, False)
            flags = {2: 0, 4: 0, 8: 1, 16: 2}[a.duration_base]
            new = None
            if s_up and s_dn:                              # 머리 하나를 두 성부가 함께 쓴다
                if all(ik._flag_strokes(gray, SimpleNamespace(src_stem=s, src_bbox=a.src_bbox), il) == flags for s in (s_up, s_dn)):
                    new = (a.src_bbox, s_up, s_dn)
            elif bool(s_up) != bool(s_dn):
                want = not s_up                            # 짝의 기둥은 반대쪽
                ra, rb = (cy - 5.5 * il, cy - 0.8 * h) if want else (cy + 0.8 * h, cy + 5.5 * il)
                ra, rb = int(max(0, ra)), int(min(H, rb))
                xa, xb = int(max(0, x0 - 0.3 * il)), int(min(W, x0 + w + 0.3 * il))
                k = max(3, int(0.55 * il))
                reg = cv2.morphologyEx((gray[ra:rb, xa:xb] < 140).astype(np.uint8), cv2.MORPH_OPEN,
                                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                if a.duration_base >= 4 and reg.size:
                    nn, _l, st, _c = cv2.connectedComponentsWithStats(reg, connectivity=8)
                    q = []
                    for j in range(1, nn):
                        x, y, bw, bh, ar = (int(v) for v in st[j])
                        if 0.8 * w <= bw <= 1.2 * w and 0.75 * h <= bh <= 1.25 * h and ar >= 0.6 * bw * bh and y > 0 and y + bh < rb - ra:
                            box = (x + xa, y + ra, bw, bh)
                            s = stem(box, want)
                            if s and ik._flag_strokes(gray, SimpleNamespace(src_stem=s, src_bbox=box), il) == flags \
                                    and (ik._dot_count_up(gray, SimpleNamespace(src_bbox=box), il) == 1) == bool(a.dotted):
                                q.append((box, s))
                    if len(q) == 1:
                        new = (q[0][0], s_up or q[0][1], s_dn or q[0][1])
            if not new:
                continue
            box, su, sd = new
            step_no = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
            dia = a.octave * 7 + step_no[a.step] - int(round((box[1] + box[3] / 2.0 - cy) / (il / 2.0)))
            st0 = (ed.validate(score).get(m.number) or ("",))[0]
            e = copy.copy(a)
            e.articulations, e.dynamic, e.harmony, e.harmony2 = [], None, None, None
            e.accidental, e.tie_start, e.tie_stop = None, False, False
            e.src_bbox, e.src_x, e.step, e.octave = tuple(int(v) for v in box), int(box[0]), "CDEFGAB"[dia % 7], dia // 7
            e.alter = a.alter if (e.step, e.octave) == (a.step, a.octave) else _alter_map(score.key_at(m.number)).get(e.step, 0)
            e.auto_added = e.synthetic = True
            old = (a.voice_no, a.src_stem, getattr(a, "stem_dir_img", None))
            vu, vd = 1, 2
            ups, dns = [], []
            for q in score.measures:                       # 이 보표에서 위 기둥·아래 기둥 성부의 번호
                for o in q.elements:
                    s = getattr(o, "src_stem", None)
                    if o.staff_no == sn and o.kind == "note" and s and o.src_bbox and len({z.voice_no for z in q.elements if z.staff_no == sn}) >= 2:
                        (ups if s[1] < o.src_bbox[1] - 0.5 * il else dns).append(o.voice_no)
            if ups and dns:
                vu, vd = max(set(ups), key=ups.count), max(set(dns), key=dns.count)
            if vu == vd:
                continue
            a_up = bool(s_up) and not (s_dn and a.voice_no == vd)
            a.voice_no, a.src_stem = (vu, su) if a_up else (vd, sd)
            e.voice_no, e.src_stem = (vd, sd) if a_up else (vu, su)
            a.stem_dir_img, e.stem_dir_img = ("up", "down") if a_up else ("down", "up")
            m.elements.append(e)
            uh0 = getattr(m, "unexplained_heads", None)
            if uh0:                                        # '숨은 성부 음이 있다'던 표시가 이 음이다 — 이제 쉼표 생략으로 볼 수 있다
                m.unexplained_heads = {k_: v_ - (k_ == sn) for k_, v_ in uh0.items() if v_ - (k_ == sn) > 0}
            st1 = (ed.validate(score).get(m.number) or ("",))[0]
            if st0 in good and st1 not in good:
                m.elements.remove(e)
                m.unexplained_heads = uh0
                a.voice_no, a.src_stem, a.stem_dir_img = old
                continue
            m.elements.sort(key=lambda q: (q.src_x if q.src_x is not None else 0))
            out.append(m.number)
    return out


def measure_tail_key(score, gray, staff_groups):
    """[v9.73] 줄 끝 마지막 마디선 뒤 예고 조표(천 개의 바람이 되어 2쪽 끝: ♮ 하나와 ♯ 넷)의 기호마다 가운데 x →
    header_x[줄][1]["tail_key_xs"]. 다음 줄의 조표는 쪽이 바뀐 뒤에야 알므로, 기호 수가 맞는지는 그릴 때 확인한다. 반환: 잰 줄 수."""
    n = 0
    for sid, xe in (getattr(score, "staff_tail", None) or {}).items():
        last = max((m for m in score.measures if m.system == sid), key=lambda q: q.number, default=None)
        grp = (staff_groups or {}).get(sid) or []
        bd = getattr(last, "_src_bounds", None) if last is not None else None
        if not grp or not bd or bd[1] > 1e8:
            continue
        ys = grp[0]
        il = _il(ys)
        x0, x1 = int(bd[1] - 0.3 * il), int(min(gray.shape[1], xe + 0.5 * il))
        y0, y1 = int(max(0, ys[0] - 2.5 * il)), int(min(gray.shape[0], ys[4] + 1.5 * il))
        if x1 - x0 < il:
            continue
        r = cv2.morphologyEx(_no_staff((gray[y0:y1, x0:x1] < 140).astype(np.uint8), ys, y0, il), cv2.MORPH_CLOSE,
                             np.ones((max(3, int(0.22 * il)), 1), np.uint8))
        k, _l, st, _c = cv2.connectedComponentsWithStats(r, connectivity=8)
        cs = []
        for j in range(1, k):
            x, y, w, h, ar = (int(v) for v in st[j])
            if h >= 3.6 * il or (w < 0.4 * il and h >= 3.2 * il) or ar < 0.1 * il * il:
                continue                                   # 마디선·부스러기
            if not (0.5 * il <= w <= 1.35 * il and 1.6 * il <= h <= 3.3 * il):
                cs = []                                    # 조표가 아닌 것이 섞였다
                break
            cs.append(x + w / 2.0 + x0)
        if cs:
            score.header_x = getattr(score, "header_x", None) or {}
            score.header_x.setdefault(sid, {}).setdefault(1, {})["tail_key_xs"] = [float(v) for v in sorted(cs)]
            n += 1
    return n


def join_continuing_voices(score):
    """[v9.73] 한 보표가 세 성부 이상으로 읽혔는데, 음 하나뿐인 성부가 다른 성부의 뒤를 이어 마디를 정확히 채우면 그 성부의 음이다
    (사냥꾼의 합창 18마디: 4분·8분쉼표 | 8분). 재생·MusicXML에서 제자리에 놓이도록 번호를 합친다. 반환: 마디 번호들."""
    from score import editing as ed
    out = []
    for m in score.measures:
        cap = ed._capacity_of(score, m)
        for sn in {e.staff_no for e in m.elements}:
            vs = {}
            for e in m.elements:
                if e.staff_no == sn and not e.is_grace and e.src_x is not None:
                    vs.setdefault(e.voice_no, []).append(e)
            if len(vs) < 3:
                continue
            tot = {k[1]: v for k, v in m.quarter_sum_by_voice(cap).items() if k[0] == sn}
            for b in [v for v, es in vs.items() if len(es) == 1]:
                q = [a for a in vs if a != b and abs(tot.get(a, 0) + tot.get(b, 0) - cap) < 0.01
                     and max(e.src_x for e in vs[a]) + 0.5 * (vs[b][0].src_bbox[2] if vs[b][0].src_bbox else 20) < vs[b][0].src_x]
                if len(q) == 1:
                    vs[b][0].voice_no = q[0]
                    out.append(m.number)
                    break
    return out


def compose_second_voice(score, gray, staff_groups):
    """[v9.73] 두 성부 마디에서 한 성부가 통째로(또는 거의) 빠졌는데 남은 것만으로 박자가 맞아 버린 것(하얀 겨울로 간다 34마디: 위 성부
    4분쉼표·점4분·8분 / 음악사 39마디: 아래 성부 마름모 음 넷과 쉼표). 읽히지 않은 까만 머리와 쉼표를 원본에서 모아, 위 기둥 음들과
    아래 기둥 음들이 (쉼표를 나누어 가져) 각각 마디를 정확히 채우는 방법이 하나뿐일 때만 넣는다. 반환: 마디 번호들."""
    import itertools
    from . import brush, ink_check as ik
    from score import editing as ed
    from score.model import Element, _alter_map
    H, W = gray.shape[:2]
    step_no = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
    dur = lambda b, d: 4.0 / b * (1.5 if d else 1.0)
    out = []
    ms = sorted(score.measures, key=lambda q: q.number)
    for m in ms:
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if len(grp) != 1 or not bd or getattr(m, "free_meter", False):
            continue
        cap = ed._capacity_of(score, m)
        if ed.measure_status(m, cap) != "ok":
            continue
        els = [e for e in m.elements if not e.is_grace]
        if not els or len(els) > 8 or any(not e.src_bbox or e.chord_group not in (-1, None) or getattr(e, "in_triplet", False) for e in els):
            continue
        ys = grp[0]
        il = _il(ys)
        xa, xb = int(max(0, bd[0] + 0.3 * il)), int(min(W, min(bd[1], W) - 0.2 * il))
        ya, yb = int(max(0, ys[0] - 3.6 * il)), int(min(H, ys[4] + 3.6 * il))
        if xb - xa < 4 * il:
            continue
        raw = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
        ns = _no_staff(raw, ys, ya, il)
        for e in els:                                      # 이미 읽은 것은 지운다
            x, y, w, h = e.src_bbox
            p = int(0.12 * il)
            ns[max(0, int(y - ya) - p):max(0, int(y + h - ya) + p), max(0, int(x - xa) - p):max(0, int(x + w - xa) + p)] = 0
        k = max(3, int(0.5 * il))
        op = cv2.morphologyEx(cv2.morphologyEx(ns, cv2.MORPH_CLOSE, np.ones((max(3, int(0.2 * il)), 1), np.uint8)), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, _l, st, _c = cv2.connectedComponentsWithStats(op, connectivity=8)
        heads = []
        for j in range(1, n):
            x, y, w, h, ar = (int(v) for v in st[j])
            if not (0.75 * il <= w <= 1.6 * il and 0.65 * il <= h <= 1.3 * il):
                continue
            box = (x + xa, y + ya, w, h)
            hy = y + ya + h / 2.0
            off = max(ys[0] - hy, hy - ys[4]) / il
            if off > 0.8:                                  # 오선 밖 머리는 덧줄이 있어야 한다(빠르기표 ♩=110의 음표를 거른다)
                ly = int(ys[0] - il if hy < ys[0] else ys[4] + il)
                side = [gray[max(0, ly - 3):ly + 4, int(max(0, c - 1)):int(c + 2)].min() < 140
                        for c in (box[0] - 0.2 * il, box[0] + w + 0.2 * il) if 0 <= c < W - 2]
                if not side or not all(side):
                    continue
            pr = ik._ink_stem_probe(gray, box, il)
            if pr is None or pr.src_stem[2] - pr.src_stem[1] < 2.0 * il:
                continue
            fl = max(int(ik._flag_strokes(gray, pr, il) or 0), int(bool(ik._beam_at_stem(gray, pr, il))))
            if fl > 1:
                continue
            fill = ar / float(w * h)
            heads.append({"box": box, "base": 4 * 2 ** fl, "dot": ik._dot_count_up(gray, pr, il) == 1, "up": pr.stem_dir_img == "up",
                          "stem": pr.src_stem, "head": "diamond" if fill < 0.66 else "", "new": True})
        if not heads or len(heads) > 8:
            continue
        # 읽히지 않은 쉼표
        for q in heads:
            x, y, w, h = q["box"]
            ns[max(0, int(y - ya) - 2):int(y + h - ya) + 2, max(0, int(x - xa) - 2):int(x + w - xa) + 2] = 0
        n, lab, st, _c = cv2.connectedComponentsWithStats(cv2.morphologyEx(ns, cv2.MORPH_CLOSE, np.ones((max(3, int(0.2 * il)), 1), np.uint8)), connectivity=8)
        rests = []
        for j in range(1, n):
            x, y, w, h, ar = (int(v) for v in st[j])
            cx, cy = x + xa + w / 2.0, y + ya + h / 2.0
            if 0.9 * il <= w <= 1.7 * il and 0.3 * il <= h <= 0.7 * il and ar >= 0.8 * w * h:
                # 막대: 줄 위에 얹힌 것은 2분쉼표(줄에 매달린 온쉼표는 다루지 않는다)
                d = min((abs(y + ya + h - t) for t in list(ys) + [ys[0] - il, ys[4] + il]))
                if d < 0.25 * il:
                    rests.append({"box": (x + xa, y + ya, w, h), "base": 2, "dot": False, "new": True})
                continue
            if not (1.4 * il <= h <= 3.4 * il and 0.6 * il <= w <= 1.4 * il):
                continue
            c = lab[y:y + h, x:x + w] == j
            sc = brush.match_templates(c, il)
            rk = [t for t in ("rest:4", "rest:8") if t in sc]
            if rk:
                b = max(rk, key=lambda t: sc[t])
                if sc[b] >= 0.6 and sc[b] >= max(sc.values()) - 0.02:
                    rests.append({"box": (x + xa, y + ya, w, h), "base": int(b[5:]), "dot": False, "new": True})
        known = []
        bad = False
        for e in els:
            if e.kind == "note":
                s = getattr(e, "src_stem", None)
                if not s:
                    bad = True
                    break
                known.append({"el": e, "base": e.duration_base, "dot": bool(e.dotted), "up": s[1] < e.src_bbox[1] - 0.5 * il, "box": e.src_bbox})
            else:
                rests.append({"el": e, "base": e.duration_base, "dot": bool(e.dotted), "box": e.src_bbox})
        if bad or len(rests) > 7:
            continue
        # 놓친 8분쉼표는 한 마디에서 흔히 마지막 고비 — 배치가 하나뿐일 때만 인정
        notes = known + heads
        if any(q.get("base") in (32, 64) for q in notes):
            continue
        nu = sum(dur(q["base"], q["dot"]) for q in notes if q["up"])
        nd = sum(dur(q["base"], q["dot"]) for q in notes if not q["up"])
        if nu == 0 or nd == 0:
            continue
        sols = [c for c in itertools.product((True, False), repeat=len(rests))
                if abs(nu + sum(dur(r["base"], r["dot"]) for r, u in zip(rests, c) if u) - cap) < 0.01
                and abs(nd + sum(dur(r["base"], r["dot"]) for r, u in zip(rests, c) if not u) - cap) < 0.01]
        if len(sols) > 1:                                  # 위 성부 쉼표는 아래 성부 쉼표보다 높이 있다
            def order(c):
                a = [r["box"][1] + r["box"][3] / 2.0 for r, u in zip(rests, c) if u]
                b = [r["box"][1] + r["box"][3] / 2.0 for r, u in zip(rests, c) if not u]
                return not a or not b or max(a) < min(b)
            sols = [c for c in sols if order(c)]
        if len(sols) != 1:
            continue
        ref = next((q["el"] for q in known), None)
        if ref is None:
            continue
        rcy = ref.src_bbox[1] + ref.src_bbox[3] / 2.0
        old = [(e, e.voice_no) for e in els]
        for q in known:
            q["el"].voice_no = 1 if q["up"] else 2
        for q in heads:                                    # 같은 성부의 읽힌 음이 모두 마름모면 새 음도 마름모다
            t = {(getattr(z["el"], "head", "") or "") for z in known if z["up"] == q["up"]}
            if len(t) == 1:
                q["head"] = t.pop()
        added = []
        bg = max([e.beam_group for mm in ms for e in mm.elements] + [0]) + 1
        for q in heads:
            x, y, w, h = q["box"]
            same = [t["el"].src_bbox for t in known if (getattr(t["el"], "head", "") or "") == q["head"] and t["base"] >= 4]
            w1, h1 = (same[0][2], same[0][3]) if same else (int(round(1.2 * il)), int(round(1.02 * il)))
            x, y = int(round(x + w / 2.0 - w1 / 2.0)), int(round(y + h / 2.0 - h1 / 2.0))      # 열기 연산으로 줄어든 상자를 보통 머리 크기로
            w, h = w1, h1
            q["box"] = (x, y, w, h)
            dia = ref.octave * 7 + step_no[ref.step] - int(round((y + h / 2.0 - rcy) / (il / 2.0)))
            e = Element(kind="note", duration_base=q["base"], dotted=q["dot"], step="CDEFGAB"[dia % 7], octave=dia // 7,
                        alter=_alter_map(score.key_at(m.number)).get("CDEFGAB"[dia % 7], 0), src_bbox=q["box"], src_x=int(x), staff_no=1,
                        voice_no=1 if q["up"] else 2, synthetic=True)
            e.head, e.src_stem, e.stem_dir_img, e.auto_added = q["head"], q["stem"], "up" if q["up"] else "down", True
            added.append(e)
        for r, u in zip(rests, sols[0]):
            if "el" in r:
                r["el"].voice_no = 1 if u else 2
                continue
            x, y, w, h = r["box"]
            e = Element(kind="rest", duration_base=r["base"], dotted=False, src_bbox=r["box"], src_x=int(x), staff_no=1,
                        # 자리를 원본에서 쟀으므로 synthetic이 아니다(그 높이에 그대로 그린다)
                        voice_no=1 if u else 2, synthetic=False)
            e.auto_added = True
            added.append(e)
        m.elements += added
        if ed.measure_status(m, cap) != "ok":
            m.elements = [e for e in m.elements if not any(e is a for a in added)]
            for e, v in old:
                e.voice_no = v
            continue
        m.elements.sort(key=lambda e: e.src_x if e.src_x is not None else 0)
        for v in (1, 2):                                   # 새로 넣은 이웃 8분끼리 빔으로 묶는다
            seq = [e for e in m.elements if e.voice_no == v and not e.is_grace]
            for a, b in zip(seq, seq[1:]):
                if a.kind == b.kind == "note" and a.duration_base >= 8 and b.duration_base >= 8 and (a in added or b in added) \
                        and ik._beam_between_tips(gray, a, b, il):
                    g = a.beam_group if a.beam_group not in (-1, None) else bg
                    a.beam_group = b.beam_group = g
                    bg = max(bg, g) + 1
        m.unexplained_heads = None
        out.append(m.number)
    return out


def separate_nested_slurs(score, gray, staff_groups):
    """[v9.73] 같은 음에서 함께 끝나는 두 이음줄(경복궁타령 2마디): 안쪽 선을 재다가 위의 바깥 선으로 옮겨 탄다. 바깥 선과 떨어진
    둘째 획만 모아 안쪽 선을 다시 잰다. 반환: 고친 수."""
    H, W = gray.shape[:2]
    n = 0
    t = np.linspace(0, 1, 80)

    def pts(a):
        if getattr(a, "src_poly", None):
            return np.array([p[0] for p in a.src_poly], float), np.array([p[1] for p in a.src_poly], float)
        c = getattr(a, "src_curve", None)
        if not c:
            return None
        return ((1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[2] + 3 * (1 - t) * t ** 2 * c[4] + t ** 3 * c[6],
                (1 - t) ** 3 * c[1] + 3 * (1 - t) ** 2 * t * c[3] + 3 * (1 - t) * t ** 2 * c[5] + t ** 3 * c[7])
    where = {id(e): m for m in score.measures for e in m.elements}
    for b in score.arcs:
        if not b.start or not b.stop or not b.start.src_bbox or not b.stop.src_bbox or not getattr(b, "src_above", False):
            continue
        out = [a for a in score.arcs if a is not b and a.stop is b.stop and a.start and a.start.src_bbox and getattr(a, "src_above", False)
               and a.start.src_bbox[0] < b.start.src_bbox[0] - b.start.src_bbox[2]]
        m = where.get(id(b.start))
        if len(out) != 1 or m is None:
            continue
        pa, pb = pts(out[0]), pts(b)
        grp = (staff_groups or {}).get(m.system) or []
        if pa is None or pb is None or b.start.staff_no - 1 >= len(grp):
            continue
        ys = grp[b.start.staff_no - 1]
        il = _il(ys)
        x0, x1 = int(max(0, b.start.src_bbox[0])), int(min(W - 1, b.stop.src_bbox[0] + b.stop.src_bbox[2]))
        ya, yb = int(max(0, min(pa[1].min(), pb[1].min()) - il)), int(min(H, max(b.start.src_bbox[1], b.stop.src_bbox[1]) + 0.2 * il))
        ink = _no_staff((gray[ya:yb, x0:x1 + 1] < 140).astype(np.uint8), ys, ya, il)
        for o in m.elements:                               # 음 머리·기둥은 뺀다
            if o.src_bbox:
                ox, oy, ow, oh = o.src_bbox
                ink[max(0, int(oy - ya) - 2):, max(0, int(ox - x0) - 2):max(0, int(ox + ow - x0) + 3)] = 0
        qx, qy = [], []
        for x in range(ink.shape[1]):
            v = np.nonzero(ink[:, x])[0]
            if not len(v):
                continue
            oy = float(np.interp(x + x0, pa[0], pa[1])) - ya
            for r in np.split(v, np.nonzero(np.diff(v) > 1)[0] + 1):
                c = (r[0] + r[-1]) / 2.0
                if len(r) <= 0.4 * il and c > oy + 0.25 * il:
                    qx.append(x + x0)
                    qy.append(c + ya)
                    break
        if len(qx) < 0.35 * (x1 - x0):
            continue
        qx, qy = np.array(qx, float), np.array(qy, float)
        cf = np.polyfit(qx, qy, 3)
        ok = np.abs(np.polyval(cf, qx) - qy) < 0.12 * il
        if ok.mean() < 0.8:
            continue
        cf = np.polyfit(qx[ok], qy[ok], 3)
        if np.abs(np.interp(qx[ok], pb[0], pb[1]) - np.polyval(cf, qx[ok])).max() < 0.2 * il:
            continue                                       # 이미 잘 재어졌다
        xs = np.linspace(qx[ok].min(), max(qx[ok].max(), min(x1, pa[0].max())), 12)
        b.src_poly = [(float(x), float(np.polyval(cf, x))) for x in xs]
        n += 1
    return n


def find_gugak_marks(score, gray, staff_groups):
    """[v9.73] 국악 악보(국악식 박자표·요성 등)에서 음 둘레에 홀로 찍힌 표시 셋을 원본 윤곽 그대로 가까운 음에 붙인다(편수대엽 1마디):
    점 뒤로 휘어 내리는 획(퇴성), 괄호로 싼 '(—)', 오선 위의 짧은 '<'. 반환: 마디 번호들."""
    kinds = ("yoseong", "toeseong", "chuseong", "orn_shape")
    if not (str(getattr(score, "ts_symbol", "") or "").startswith("gugak") or getattr(score, "_gugak_boxes", None)
            or sum(a.get("kind") in kinds for m in score.measures for e in m.elements for a in (e.articulations or [])) >= 3):
        return []
    H, W = gray.shape[:2]
    out = []
    for sid, grp in (staff_groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            ns = [(m, e, e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0) for m in score.measures if m.system == sid
                  for e in m.elements if e.kind == "note" and e.src_bbox and e.staff_no == sn and not e.is_grace]
            if len(ns) < 2:
                continue
            ya, yb = int(max(0, ys[0] - 5 * il)), int(min(H, ys[4] + 0.3 * il))
            raw = (gray[ya:yb] < 140).astype(np.uint8)
            r = cv2.morphologyEx(_no_staff(raw, ys, ya, il), cv2.MORPH_CLOSE, np.ones((max(3, int(0.22 * il)), 3), np.uint8))
            k, lab, st, _c = cv2.connectedComponentsWithStats(r, connectivity=8)
            box = [tuple(int(v) for v in st[j]) for j in range(k)]

            def put(js, note, kind):
                m, e, cx, cy = note
                x0, y0 = min(box[j][0] for j in js), min(box[j][1] for j in js)
                x1, y1 = max(box[j][0] + box[j][2] for j in js), max(box[j][1] + box[j][3] for j in js)
                gx, gy = (x0 + x1) / 2.0, (y0 + y1) / 2.0 + ya
                if any(a.get("kind") in kinds and a.get("dx") is not None and abs(cx + a["dx"] - gx) < 0.8 * il and abs(cy + a["dy"] - gy) < 0.8 * il
                       for _m, q, qx, qy in ns if q is e for a in (q.articulations or [])):
                    return
                a_, b_ = max(0, y0 - 2), max(0, x0 - 2)
                poly = _outline(raw[a_:y1 + 2, b_:x1 + 2].copy(), np.isin(lab[a_:y1 + 2, b_:x1 + 2], js), b_ - cx, a_ + ya - cy)
                if poly:
                    e.articulations = list(e.articulations or []) + [
                        {"kind": kind, "above": gy < cy, "dx": gx - cx, "dy": gy - cy, "poly": poly, "w": float(x1 - x0)}]
                    out.append(m.number)
            for j in range(1, k):
                x, y, w, h, ar = box[j]
                if y == 0 or ar < 6:
                    continue
                c = lab[y:y + h, x:x + w] == j
                # 1) 점 뒤에서 오른쪽으로 갔다가 아래로 휘어 내리는 획
                if 0.8 * il <= w <= 1.9 * il and 1.0 * il <= h <= 2.2 * il and ar <= 0.42 * w * h:
                    near = [t for t in ns if 0.4 * il <= x - (t[2] + 0.6 * il) <= 1.6 * il and abs(y + ya - t[3]) <= 0.9 * il]
                    cols = [np.nonzero(c[:, q])[0] for q in range(w)]
                    rows = [np.nonzero(c[q])[0] for q in range(h)]
                    if near and all(len(q) for q in cols) and all(len(q) for q in rows) \
                            and cols[0].mean() < 0.35 * h and rows[-1].mean() > 0.6 * w \
                            and cols[int(0.65 * w)].mean() < cols[0].mean() + 0.45 * (h - cols[0].mean()):
                        put([j], max(near, key=lambda t: t[2]), "toeseong")
                        continue
                # 2) '(—)' : 괄호 – 가로 막대 – 괄호
                if 0.8 * il <= w <= 2.2 * il and h <= 0.45 * il and ar >= 0.7 * w * h and y + h < ys[0] - ya:
                    cy_ = y + h / 2.0
                    side = [q for q in range(1, k) if q != j and box[q][2] <= 0.5 * il and 0.8 * il <= box[q][3] <= 1.9 * il
                            and abs(box[q][1] + box[q][3] / 2.0 - cy_) <= 0.3 * il]
                    lt = [q for q in side if 0 <= x - box[q][0] - box[q][2] <= 0.5 * il]
                    rt = [q for q in side if 0 <= box[q][0] - x - w <= 0.5 * il]
                    if len(lt) == 1 and len(rt) == 1:
                        put([lt[0], j, rt[0]], min(ns, key=lambda t: abs(t[2] - x - w / 2.0)), "orn_shape")
                        continue
                # 3) 오선 위의 짧은 '<' 또는 '>' — 한쪽 끝에서 만나는 곧은 두 획
                if 1.5 * il <= w <= 4.5 * il and 0.8 * il <= h <= 2.0 * il and ar <= 0.35 * w * h and y + h < ys[0] - ya:
                    rr = [np.split(v, np.nonzero(np.diff(v) > 1)[0] + 1) if len(v) else [] for v in (np.nonzero(c[:, q])[0] for q in range(w))]
                    op, cl = int(0.85 * w), int(0.06 * w)
                    for d in (1, -1):
                        q = rr if d > 0 else rr[::-1]
                        if len(q[cl]) != 1 or len(q[op]) != 2:
                            continue
                        two = [i for i in range(w) if len(q[i]) == 2]
                        if len(two) < 0.55 * w:
                            continue
                        good = True
                        for s in (0, 1):
                            v = np.array([q[i][s].mean() for i in two])
                            f = np.polyfit(two, v, 1)
                            good &= bool(np.abs(np.polyval(f, two) - v).max() < 0.12 * il and (f[0] < 0) == (s == 0))
                        if good:
                            put([j], min(ns, key=lambda t: abs(t[2] - x - w / 2.0)), "orn_shape")
                            break
    return out


def find_ink_hairpins(score, gray, staff_groups):
    """[v9.98] 셈여림 쐐기를 원본의 두 곧은 선에서 직접 찾는다. 놓친 것(오 내 사랑 13마디, 줄을 넘어 이어진 음악사 71마디)은 넣고,
    이미 있는 것은 두 선을 원본에서 잰 자리로 바꾼다(아래 선이 밑의 이음줄·빔 쪽으로 끌려간 첫눈 25마디·하얀 겨울 19마디).
    한 덩어리(끝이 만남)이거나 양 끝이 나란한 두 가는 선(끝이 열림)만 본다. 반환 (넣은 마디들, 다시 잰 수)."""
    from score.model import Hairpin
    H, W = gray.shape[:2]
    added, fixed = [], 0
    hps = score.hairpins

    def line(px, py, il):
        if len(px) < 1.5 * il:
            return None
        px, py = np.array(px, float), np.array(py, float)
        c = np.polyfit(px, py, 1)
        d = np.abs(np.polyval(c, px) - py)
        return c if np.percentile(d, 95) <= max(1.5, 0.07 * il) else None
    for sid, grp in (staff_groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            ns = sorted(((e.src_bbox[0] + e.src_bbox[2] / 2.0, m, e) for m in score.measures if m.system == sid for e in m.elements
                         if e.kind == "note" and e.src_bbox and e.staff_no == sn and not e.is_grace), key=lambda t: t[0])
            if len(ns) < 2:
                continue
            for ya, yb in ((ys[0] - 6.0 * il, ys[0] - 0.12 * il), (ys[4] + 0.12 * il, ys[4] + 6.0 * il)):
                ya, yb = int(max(0, ya)), int(min(H, yb))
                if yb - ya < il:
                    continue
                k, lab, st, _c = _ccs((gray[ya:yb] < 140).astype(np.uint8), 8)
                one, half = [], []
                for j in range(1, k):
                    x, y, w, h, ar = (int(v) for v in st[j])
                    if w < 1.8 * il or h > 3.2 * il or ar > 2 * 0.24 * il * w:
                        continue
                    if y == 0 or y + h >= yb - ya:                 # 띠의 끝에 닿은 것(옆 줄의 오선 등)
                        continue
                    q = lab[y:y + h, x:x + w] == j
                    top, bot = q.argmax(0), h - 1 - q[::-1].argmax(0)
                    fill = q.sum(0)
                    th = float(np.median(fill))
                    gap = bot - top + 1 - fill                     # 두 선 사이의 빈 곳
                    if (gap > 0.12 * il).mean() > 0.35 and th <= 0.5 * il:
                        # 끝이 만난 쐐기: 벌어진 열에서 위·아래 선을 따로 잰다
                        xs = np.nonzero(gap > 0.12 * il)[0]
                        t2 = max(1.0, th / 2.0)
                        lu, ll = line(x + xs, ya + y + top[xs] + t2 / 2.0, il), line(x + xs, ya + y + bot[xs] - t2 / 2.0, il)
                        if lu is not None and ll is not None:
                            one.append((x, x + w, lu, ll))
                    elif th <= 0.3 * il and (gap > 0.12 * il).mean() < 0.05:
                        c = line(x + np.arange(w), ya + y + (top + bot) / 2.0, il)
                        if c is not None and 0.004 < abs(c[0]) < 0.35:
                            half.append((x, x + w, c))
                for i, (x0, x1, c) in enumerate(half):             # 줄을 넘어온 쐐기: 끝이 열린 두 선
                    for x2, x3, d in half[i + 1:]:
                        if abs(x0 - x2) <= 0.25 * il and abs(x1 - x3) <= 0.25 * il and c[0] * d[0] < 0:
                            u, l = (c, d) if np.polyval(c, x0) < np.polyval(d, x0) else (d, c)
                            one.append((min(x0, x2), max(x1, x3), u, l))
                for x0, x1, u, l in one:
                    g0, g1 = np.polyval(l, x0) - np.polyval(u, x0), np.polyval(l, x1) - np.polyval(u, x1)
                    lo, hi = sorted((g0, g1))
                    if not (0.45 * il <= hi <= 2.4 * il and -0.3 * il <= lo <= 0.75 * hi) or hi - lo < 0.25 * il \
                            or abs(u[0] + l[0]) > 0.12 + 0.5 * abs(u[0] - l[0]) or x1 - x0 < 1.6 * hi:
                        continue
                    kind = "cresc" if g1 > g0 else "decresc"
                    ends = [float(np.polyval(c, x)) for c in (u, l) for x in (x0, x1)]
                    y = sum(ends) / 4.0
                    same = [hp for hp in hps if hp.x1 is not None and hp.y is not None and not getattr(hp, "text", None)
                            and min(hp.x2, x1) - max(hp.x1, x0) > 0.5 * min(x1 - x0, hp.x2 - hp.x1) and abs(hp.y - y) < 1.2 * il]
                    if same:
                        hp = same[0]
                        if hp.kind == kind:
                            hp.x1, hp.x2, hp.y, hp.h = float(x0), float(x1), y, float(hi)
                            hp.lines = tuple(v - y for v in ends)
                            fixed += 1
                        continue
                    a = min(ns, key=lambda t: abs(t[0] - x0))
                    b = min(ns, key=lambda t: abs(t[0] - x1))
                    if b[2] is a[2] or b[0] <= a[0]:
                        b = next((t for t in ns if t[0] > a[0] + 0.5 * il), None) or next(
                            ((0, m, e) for m in score.measures if m.number > a[1].number for e in m.elements
                             if e.kind == "note" and e.staff_no == sn and not e.is_grace), a)
                    hp = Hairpin(start=a[2], stop=b[2], kind=kind, auto=True, x1=float(x0), x2=float(x1), y=y, h=float(hi))
                    hp.lines = tuple(v - y for v in ends)
                    hps.append(hp)
                    added.append(a[1].number)
    return sorted(set(added)), fixed


def settle_leading_bars(score, barlines, barline_types):
    """[v9.98] 줄 맨 앞의 도돌이 시작(굵은 선)을 Audiveris가 마디선으로도 세어, 마디선 수가 마디 수보다 하나 많은 줄(교과서 3018 5번째 줄):
    그 줄의 마디선이 모두 짐작한 자리에 그려지고 도돌이표가 빠졌다. 앞의 것은 마디선에서 빼고 도돌이 자리로 쓴다. 반환: 마디 번호들."""
    out = []
    for sid, xs in list((barlines or {}).items()):
        ms = sorted((m for m in score.measures if m.system == sid), key=lambda m: m.number)
        left = [e.src_bbox[0] for e in (ms[0].elements if ms else []) if e.src_bbox]
        if not left or len(xs) != len(ms) + 1:
            continue
        x = min(xs)
        if x >= min(left):
            continue
        barlines[sid] = sorted(xs)[1:]
        kind = next((v for k, v in (barline_types or {}).items() if abs(k - x) < 3 and v == "repeat_start"), None)
        if kind or getattr(ms[0], "start_repeat", False):
            ms[0].start_repeat = True
            if getattr(ms[0], "start_repeat_x", None) is None:
                ms[0].start_repeat_x = float(x)
            for m in score.measures:                       # 앞줄 끝에 옮겨 적힌 것
                if m.number == ms[0].number - 1 and m.end_barline == "repeat_start":
                    m.end_barline = "normal"
        out.append(ms[0].number)
    return out


def reorder_added(score):
    """[v9.98] 나중에 되살린 음·쉼표가 목록 끝에 붙어, 같은 성부에서 차례가 뒤바뀐 것(음악사 118마디: 셋잇단 가운데 음이 맨 뒤) — 재생 순서와
    셋잇단 묶음이 틀어진다. 원본의 가로 자리대로 제 성부의 알맞은 곳에 다시 넣는다. 반환: 마디 번호들."""
    out = []
    for m in score.measures:
        def cx(e):
            return e.src_bbox[0] + e.src_bbox[2] / 2.0
        for e in [q for q in m.elements if getattr(q, "auto_added", False) and q.src_bbox and not q.is_grace and q.src_bbox[2]]:
            i = m.elements.index(e)
            w = e.src_bbox[2] if e.kind == "note" else 1.2 * e.src_bbox[2]
            same = [(k, q) for k, q in enumerate(m.elements) if q is not e and q.src_bbox and not q.is_grace and q.staff_no == e.staff_no
                    and q.voice_no == e.voice_no]
            if any(q.chord_group == e.chord_group for _k, q in same) and e.chord_group not in (-1, None):
                continue                                   # 화음의 한 음은 화음 옆이 제자리다
            if any(abs(cx(q) - cx(e)) < 0.7 * w for _k, q in same):
                continue
            before = [k for k, q in same if k < i and cx(q) > cx(e) + 0.7 * w]
            if not before or any(k > i for k, q in same if cx(q) < cx(e)):
                continue
            m.elements.pop(i)
            m.elements.insert(min(before), e)
            out.append(m.number)
    return sorted(set(out))


def tidy_groups(score, gray, staff_groups):
    """[v9.98] ① 화음의 한 음만 빔 묶음 번호가 달라 빔이 옆 묶음까지 이어 그려진 것(하얀 겨울 35마디)을 화음의 묶음으로 맞춘다.
    ② 줄 첫 도돌이 시작의 점 자리를 원본에서 잰다(성가 295번)."""
    from omr_bridge.ink_check import _repeat_dots_at
    for m in score.measures:
        ch = {}
        for e in m.elements:
            if e.kind == "note" and not e.is_grace and e.chord_group not in (-1, None):
                ch.setdefault((e.staff_no, e.voice_no, e.chord_group), []).append(e)
        for es in ch.values():
            lead = next((e for e in es if getattr(e, "src_beams", None)), None)
            if lead is None or lead.beam_group in (-1, None):
                continue
            for e in es:
                if e.beam_group != lead.beam_group and getattr(e, "auto_added", False):
                    e.beam_group = lead.beam_group
        x = getattr(m, "start_repeat_x", None)
        grp = (staff_groups or {}).get(m.system) or []
        if getattr(m, "start_repeat", False) and x is not None and grp and gray is not None:
            il = _il(grp[0])
            d = _repeat_dots_at(gray, grp[0], il, x + 0.6 * il, x + 2.6 * il)
            if d is not None:
                m.start_repeat_dot_x = float(d)
        # [v10.90] 줄 가운데·줄 끝 반복표의 점도 원본 자리에(악보 프로그램마다 줄과 점 사이가 0.4칸쯤 다르다)
        b = getattr(m, "_src_bounds", None)
        m.rep_dot_x = None
        if m.end_barline in ("repeat_end", "repeat_start") and b and grp and gray is not None:
            il, x = _il(grp[0]), float(b[1])
            d = _repeat_dots_at(gray, grp[0], il, x - 2.6 * il, x - 0.6 * il) if m.end_barline == "repeat_end" \
                else _repeat_dots_at(gray, grp[0], il, x + 0.5 * il, x + 2.6 * il)
            if d is not None:
                m.rep_dot_x = float(d)


def pair_beamed_quarter(score, gray, staff_groups):
    """[v9.98] 빔으로 묶인 8분음표 둘에서 빔이 코드 글자에 닿아 앞(뒤) 음만 4분음표로 읽힌 것(성가 204번 4마디: 라·솔 8분 둘을 라 4분으로 —
    박자가 맞아 드러나지 않았다). 읽히지 않은 머리의 기둥 끝과 이웃 4분음표의 기둥 끝을 굵은 빔이 잇고 있으면 둘 다 8분으로 한다.
    반환: 마디 번호들."""
    from score import editing as ed
    H, W = gray.shape[:2]
    out = []
    good = ("ok", "anacrusis", "time_change")
    nxt = max([e.beam_group for m in score.measures for e in m.elements if e.beam_group is not None] + [0]) + 1
    for sug in list(getattr(score, "suggestions", None) or []):
        el = sug.get("element")
        m = next((q for q in score.measures if q.number == sug.get("measure")), None)
        st = getattr(el, "src_stem", None)
        if m is None or el is None or sug.get("chord_with") is not None or sug.get("kind") == "grace" or not st or not el.src_bbox or el.is_grace:
            continue
        grp = (staff_groups or {}).get(m.system) or []
        if el.staff_no - 1 >= len(grp) or (ed.validate(score).get(m.number) or ("",))[0] not in good:
            continue
        il = _il(grp[el.staff_no - 1])
        cx, cy = el.src_bbox[0] + el.src_bbox[2] / 2.0, el.src_bbox[1] + el.src_bbox[3] / 2.0
        up = cy - st[1] > st[2] - cy
        for e in sorted((q for q in m.elements if q.kind == "note" and q.staff_no == el.staff_no and not q.is_grace and q.src_bbox),
                        key=lambda q: abs(q.src_bbox[0] - el.src_bbox[0])):
            t = getattr(e, "src_stem", None)
            hx, hy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
            if e.duration_base != 4 or e.dotted or e.in_triplet or not t or e.chord_group not in (-1, None) or not 1.2 * il <= abs(hx - cx) <= 6 * il \
                    or (hy - t[1] > t[2] - hy) != up:
                continue
            (xa, ya), (xb, yb) = sorted([(st[0], st[1 if up else 2]), (t[0], t[1 if up else 2])])
            if abs(yb - ya) > 0.45 * abs(xb - xa):
                continue
            hit = [gray[int(np.clip(y + (d if up else -d), 0, H - 1)), int(np.clip(x, 0, W - 1))] < 140
                   for x in np.linspace(xa + 0.2 * il, xb - 0.2 * il, 24) for y in [ya + (yb - ya) * (x - xa) / (xb - xa)]
                   for d in (0.16 * il, 0.3 * il)]
            if np.mean(hit) < 0.95:
                continue
            m.elements.insert(m.elements.index(e) + (1 if cx > hx else 0), el)
            el.voice_no, el.duration_base, el.suggested, el.synthetic, el.auto_added = e.voice_no, 8, False, False, True
            e.duration_base = 8
            old, e.beam_group = e.beam_group, nxt
            el.beam_group = nxt
            if (ed.validate(score).get(m.number) or ("",))[0] in good:
                nxt += 1
                score.suggestions.remove(sug)
                uh = getattr(m, "unexplained_heads", None) or {}
                if uh.get(el.staff_no):
                    uh[el.staff_no] -= 1
                    if uh[el.staff_no] <= 0:
                        uh.pop(el.staff_no)
                out.append(m.number)
            else:
                m.elements.remove(el)
                e.duration_base, e.beam_group, el.suggested = 4, old, True
            break
    return out


def locate_flag_rest(gray, ys, il, xa, xb, base, near=None):
    """[v9.98] (xa~xb)에 찍힌 8분·16분쉼표의 자리 (x, y, w, h) — 보표 위아래 6칸까지 글꼴 모양으로 찾는다. 여럿이면 near에
    가까운 것. 없으면 None."""
    from . import brush
    H, W = gray.shape[:2]
    ya, yb = int(max(0, ys[0] - 6 * il)), int(min(H, ys[4] + 6 * il))
    xa, xb = int(max(0, xa)), int(min(W, xb))
    if xb - xa < 0.6 * il or yb <= ya:
        return None
    full = (gray[ya:yb, max(0, xa - int(3 * il)):min(W, xb + int(3 * il))] < 140).astype(np.uint8)
    off = xa - max(0, xa - int(3 * il))
    clean = _no_staff(full, ys, ya, il)[:, off:off + xb - xa]
    n, lab, st, _c = _ccs(clean.astype(np.uint8), 8)
    key, best = f"rest:{base}", None
    for j in range(1, n):
        x, y, w, h, area = st[j]
        if not (0.6 * il <= w <= 1.6 * il and 1.3 * il <= h <= 3.4 * il):
            continue
        sc = brush.match_templates(lab[y:y + h, x:x + w] == j, il).get(key, 0.0)
        if sc < 0.6:
            continue
        d = abs(ya + y - near) if near is not None else 0.0
        if best is None or d < best[0]:
            best = (d, (int(xa + x), int(ya + y), int(w), int(h)))
    return best[1] if best else None


def _ledger_ok(gray, ys, il, box):
    """오선 밖(0.8칸 넘게) 머리라면 첫 덧줄이 머리 양옆으로 나와 있는가. 오선 안이면 True."""
    x, y, w, h = box
    cy = y + h / 2.0
    if max(ys[0] - cy, cy - ys[4]) / il <= 0.8:
        return True
    ly = int(ys[0] - il if cy < ys[0] else ys[4] + il)
    W = gray.shape[1]
    side = [gray[max(0, ly - 3):ly + 4, int(max(0, c - 1)):int(c + 2)].min() < 140
            for c in (x - 0.2 * il, x + w + 0.2 * il) if 0 <= c < W - 2]
    return bool(side) and all(side)


def drop_false_added_notes(score, gray, staff_groups):
    """[v9.74] 우리가 되살려 넣은 음 가운데 머리가 아닌 것(성가 295번 3쪽: 코드 글자 A를 C6으로) — 상자가 머리답지 않게 좁고 높으며
    (높이가 폭의 1.4배 넘음) 오선 밖인데 덧줄도 없으면 지운다. 반환: 마디 번호들."""
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            if e.kind != "note" or not getattr(e, "auto_added", False) or e.is_grace or not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            if e.src_bbox[3] > 1.4 * e.src_bbox[2] and not _ledger_ok(gray, ys, il, e.src_bbox):
                m.elements.remove(e)
                score.arcs[:] = [a for a in score.arcs if a.start is not e and a.stop is not e]
                out.append(m.number)
    return out


def drop_ties_over_rests(score, gray, staff_groups):
    """[v9.74] 쉼표를 사이에 둔 두 음을 붙임줄로 이은 것(옹헤야: 8분음표–쉼표–8분음표, 원본에 선이 없음) — 붙임줄은 쉼표를 건너뛸 수
    없다. 재생하면 두 음이 한 음으로 이어지므로 지운다. 반환: 마디 번호들."""
    # 성부가 1·2로 갈려 읽힌 이웃 음끼리도 이어지므로(옹헤야), 두 음 가운데 어느 쪽 성부의 쉼표든 사이에 있으면 본다
    out = []
    seq = {}
    for m in sorted(score.measures, key=lambda q: q.number):
        for e in m.elements:
            if not e.is_grace:
                seq.setdefault(e.staff_no, []).append((m, e))
    for a in list(score.arcs):
        if a.kind != "tie" or not a.start or not a.stop or getattr(a, "src_curve", None) or getattr(a, "src_poly", None) \
                or getattr(a, "src_curve_a", None) or getattr(a, "src_curve_b", None):
            continue
        q = seq.get(a.start.staff_no) or []
        i = next((k for k, (_m, e) in enumerate(q) if e is a.start), None)
        j = next((k for k, (_m, e) in enumerate(q) if e is a.stop), None)
        if i is None or j is None or j <= i + 1 or q[i][0].system != q[j][0].system or not a.start.src_bbox or not a.stop.src_bbox:
            continue
        x0, x1, vs = a.start.src_bbox[0], a.stop.src_bbox[0], (a.start.voice_no, a.stop.voice_no)
        if not any(e.kind == "rest" and e.voice_no in vs and e.src_bbox and x0 < e.src_bbox[0] < x1 for _m, e in q[i + 1:j]):
            continue
        score.arcs.remove(a)
        a.start.tie_start = a.stop.tie_stop = False
        out.append(q[i][0].number)
    return sorted(set(out))


def add_diamond_chord_heads(score, gray, staff_groups):
    """[v9.74] 속이 빈 마름모 머리의 화음에서 가운데 머리를 놓친 것(음악사 18마디: 도·레·파 가운데 레) — 이웃 머리와 2도로 맞닿은
    마름모는 하나로 뭉쳐 읽힌다. 마름모의 네 변을 대어 보아 모두 잉크가 받치는 높이에 머리를 더한다. 반환: 마디 번호들."""
    import copy
    from score.model import _alter_map
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        ch = {}
        for e in m.elements:
            if e.kind == "note" and (getattr(e, "head", "") or "") == "diamond" and e.duration_base == 2 and e.src_bbox \
                    and e.chord_group not in (-1, None) and e.staff_no - 1 < len(grp):
                ch.setdefault((e.staff_no, e.chord_group), []).append(e)
        for (sn, _g), es in ch.items():
            ys = grp[sn - 1]
            il = _il(ys)
            half = il / 2.0
            ink = cv2.dilate(_no_staff((gray < 150).astype(np.uint8)[int(max(0, ys[0] - 4 * il)):int(min(H, ys[4] + 4 * il))],
                                       ys, int(max(0, ys[0] - 4 * il)), il), np.ones((3, 3), np.uint8))
            oy = int(max(0, ys[0] - 4 * il))

            def score_at(cx, cy, rx, ry):
                s = []
                for a, b in (((-1, 0), (0, -1)), ((0, -1), (1, 0)), ((1, 0), (0, 1)), ((0, 1), (-1, 0))):
                    t = np.linspace(0.12, 0.88, 14)
                    X = np.round(cx + rx * (a[0] + (b[0] - a[0]) * t)).astype(int)
                    Y = np.round(cy + ry * (a[1] + (b[1] - a[1]) * t) - oy).astype(int)
                    if X.min() < 0 or X.max() >= W or Y.min() < 0 or Y.max() >= ink.shape[0]:
                        return 0.0
                    s.append(float(ink[Y, X].mean()))
                return min(s)
            have = {int(round((e.src_bbox[1] + e.src_bbox[3] / 2.0 - ys[0]) / half)) for e in es}
            ref = es[0]
            cxs = sorted({e.src_bbox[0] + e.src_bbox[2] / 2.0 for e in es})
            for p in range(min(have) + 1, max(have)):      # 위아래 끝 머리 사이만
                if p in have:
                    continue
                best = max(((score_at(cx + dx, ys[0] + p * half + dy, rx * il, 0.5 * il), cx + dx) for cx in cxs
                            for dx in np.arange(-0.2 * il, 0.21 * il, 0.1 * il) for dy in (-2, -1, 0, 1, 2) for rx in (0.52, 0.56, 0.6)),
                           default=(0.0, 0.0))
                if best[0] < 0.8:
                    continue
                step_no = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
                rp = int(round((ref.src_bbox[1] + ref.src_bbox[3] / 2.0 - ys[0]) / half))
                dia = ref.octave * 7 + step_no[ref.step] - (p - rp)
                e = copy.copy(ref)
                e.step, e.octave = "CDEFGAB"[dia % 7], dia // 7
                e.alter = _alter_map(score.key_at(m.number)).get(e.step, 0)
                e.accidental, e.acc_dx, e.articulations, e.dynamic, e.harmony, e.harmony2 = None, None, [], None, None, None
                e.fermata, e.lyrics, e.tie_start, e.tie_stop, e.slur_start, e.slur_stop = False, {}, False, False, False, False
                w, h = ref.src_bbox[2], ref.src_bbox[3]
                e.src_bbox = (int(best[1] - w / 2.0), int(ys[0] + p * half - h / 2.0), w, h)
                e.auto_added = True
                m.elements.insert(m.elements.index(ref) + 1, e)
                out.append(m.number)
    return out
