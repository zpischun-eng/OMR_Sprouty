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
            if best and abs(best[0] - b1[1]) <= 1.6 * il:
                x, r = best
                col = ink[r + int(0.3 * il):r + int(1.2 * il), max(0, x - int(0.25 * il)):x + 2]
                closed = bool(col.size and col.all(axis=0).any())
                ms[j].ending_end = (float(x), closed)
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
    glyph = {"sf": "\uE536", "fp": "\uE534", "mf": "\uE52D", "mp": "\uE52C", "f": "\uE522", "p": "\uE520"}
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            d = getattr(e, "dynamic", None)
            if not d or d.get("key") not in ("sf", "fp") or d.get("x") is None or d.get("y") is None or e.staff_no - 1 >= len(grp):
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
