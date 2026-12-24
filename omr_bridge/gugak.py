"""[v5.00] 국악 악보의 한 줄 타악기 오선(장구 장단을 서양식으로 적은 줄)과 장구 장단 네모 칸.

Audiveris는 다섯 줄 오선만 읽는다. 그래서
  · 한 줄 오선: 그 줄 위아래로 줄 넷을 그려 넣어 '다섯 줄 오선'으로 만든 그림을 따로 인식시킨다.
    줄 위 음표(채편)는 가운뎃줄 위 칸(C5), 줄 아래 음표(북편)는 아래 칸(A4)으로 읽힌다. 세로줄 토막은
    오선 높이로 늘이고, 음자리표는 같은 줄 노래 오선의 것을 옮겨 붙이고, 박자표는 글꼴로 그려 넣는다.
    결과는 별도의 작은 Score(sub)로 두고 편집 악보에는 한 줄 오선으로 그린다(score.perc).
  · 네모 칸: 긴 가로줄 한 쌍과 세로 칸막이, 그 안의 기호(○ 쿵, Φ 덩, | 덕, 점선 등)를 모양째 읽어
    다시 그린다(score.janggu_boxes). 기호의 뜻은 따지지 않는다 — 같은 장단이 한 줄 오선에 있다.
  · 줄 머리 대괄호: 노래 오선에서 아래 타악기 줄·네모 칸까지 내려오는 굵은 세로 획(score.long_brackets).
좌표는 모두 그 페이지 그림(doc.stacked_bgr)의 픽셀."""
import os
import tempfile

import cv2
import numpy as np


def _ccs(img, conn=8, *a, **k):
    """[v6.30] 빈 그림이면 cv2가 죽으므로 '덩어리 없음'을 돌려준다."""
    import numpy as _np, cv2 as _cv2
    if img is None or img.size == 0 or img.shape[0] < 1 or img.shape[1] < 1:
        return 1, _np.zeros((0, 0), _np.int32), _np.zeros((1, 5), _np.int32), _np.zeros((1, 2), _np.float64)
    return _cv2.connectedComponentsWithStats(_np.ascontiguousarray(img), conn, *a, **k)


import threading as _threading
_TL = _threading.local()            # [v6.82] '타악기 줄 읽는 중' 표시를 스레드마다 — 동시 검증에서 다른 곡의 국악 처리를 막던 것


def _long_lines(ink, il):
    """가로로 12칸 이상 이어지는 줄: [(y, 두께, x0, x1)]"""
    k = int(12 * il)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    rows = np.nonzero(lines.any(axis=1))[0]
    runs = []
    for r in rows:
        if runs and r - runs[-1][-1] <= 1:
            runs[-1].append(r)
        else:
            runs.append([r])
    out = []
    for rr in runs:
        cols = np.nonzero(lines[rr[0]:rr[-1] + 1].any(axis=0))[0]
        out.append(((rr[0] + rr[-1]) / 2.0, len(rr), int(cols.min()), int(cols.max())))
    return out, lines


def find_layout(gray, staff_groups, staff_left, f=1.0):
    """줄(시스템)마다 {"line", "il", "staff", "perc": (y, x0, x1) | None, "boxes": [(x0, y0, x1, y1)],
    "bracket": (x, y0, y1, 두께) | None}. staff_groups는 Audiveris 좌표 — f를 곱해 그림 좌표로 쓴다."""
    H, W = gray.shape[:2]
    ink = (gray < 160).astype(np.uint8)
    sys_ = sorted(((sid, [[v * f for v in ys] for ys in grp]) for sid, grp in (staff_groups or {}).items() if grp),
                  key=lambda t: t[1][0][0])
    if not sys_:
        return []
    il0 = (sys_[0][1][0][4] - sys_[0][1][0][0]) / 4.0
    longs, _lm = _long_lines(ink, il0)
    staff_ys = [y for _sid, grp in sys_ for ys in grp for y in ys]
    free = [L for L in longs if all(abs(L[0] - y) > 0.35 * il0 for y in staff_ys)]
    out = []
    for i, (sid, grp) in enumerate(sys_):
        il = (grp[0][4] - grp[0][0]) / 4.0
        top, bot = grp[0][0], grp[-1][4]
        nxt = sys_[i + 1][1][0][0] if i + 1 < len(sys_) else H
        mine = sorted([L for L in free if bot + 1.0 * il < L[0] < nxt - 1.0 * il], key=lambda L: L[0])
        info = {"line": sid, "il": il, "staff": grp[0], "perc": None, "boxes": [], "bracket": None}
        used = set()
        # 네모 칸: 같은 가로 범위의 줄 한 쌍(간격 1.2~6칸) + 왼쪽 끝을 잇는 세로줄
        for a in range(len(mine)):
            for b in range(a + 1, len(mine)):
                A, B = mine[a], mine[b]
                if a in used or b in used:
                    continue
                gap = B[0] - A[0]
                if not (1.2 * il <= gap <= 6 * il) or abs(A[2] - B[2]) > il or abs(A[3] - B[3]) > il:
                    continue
                col = ink[int(A[0]):int(B[0]) + 1, max(0, A[2] - 2):A[2] + 4]
                if col.any(axis=1).mean() < 0.9:
                    continue
                used.update((a, b))
                # 윗줄이 끊긴 곳에서 상자를 나눈다
                row = ink[int(round(A[0])) - 1:int(round(A[0])) + 2, A[2]:A[3] + 1].any(axis=0)
                xs = np.nonzero(row)[0]
                segs, s0 = [], xs[0]
                for p, q in zip(xs, xs[1:]):
                    if q - p > 0.3 * il:
                        segs.append((s0, p))
                        s0 = q
                segs.append((s0, xs[-1]))
                for u, v in segs:
                    if v - u > 3 * il:
                        info["boxes"].append((A[2] + int(u), int(round(A[0])), A[2] + int(v), int(round(B[0]))))
        xl = (staff_left or {}).get(sid)
        xl = xl * f if xl is not None else None
        for a, L in enumerate(mine):
            if a in used:
                continue
            x_ref = xl if xl is not None else L[2]
            if abs(L[2] - x_ref) <= 2.5 * il and (L[3] - L[2]) > 20 * il and info["perc"] is None:
                info["perc"] = (L[0], L[2], L[3], L[1])
        # 줄 머리 대괄호: 오선 왼쪽의 굵은 세로 획이 오선 아래로 2칸 넘게 더 내려간다
        if xl is not None and (info["perc"] or info["boxes"]):
            xa, xb = int(max(0, xl - 2.2 * il)), int(max(1, xl - 0.1 * il))
            reg = ink[int(top):int(min(H, nxt - 0.5 * il)), xa:xb]
            if reg.size:
                best = None
                for c in range(reg.shape[1]):
                    colv = reg[:, c]
                    n = 0
                    while n < len(colv) and colv[n]:
                        n += 1
                    if best is None or n > best[1]:
                        best = (c, n)
                if best and best[1] > (bot - top) + 2 * il:
                    cols = [c for c in range(reg.shape[1]) if reg[:int(best[1] * 0.9), c].mean() > 0.95]
                    thick = [c for c in cols if abs(c - best[0]) <= il]
                    if len(thick) >= max(3, 0.2 * il):
                        nl = 0                          # [v10.0] 아래 꺾쇠를 뺀 획의 끝(꺾쇠는 그릴 때 붙는다): 왼쪽 끝 열에서 잰다
                        while nl < reg.shape[0] and reg[nl, min(thick)]:
                            nl += 1
                        cx_ = xa + max(thick) + int(0.35 * il)
                        curl = nl and ink[int(top + nl - 0.5 * il):int(min(H, top + nl + 0.7 * il)), cx_:cx_ + 3].any()
                        y1_ = top + nl - 0.52 * il if curl else top + best[1]
                        info["bracket"] = (xa + (min(thick) + max(thick)) / 2.0, float(top), float(y1_),
                                           float(max(thick) - min(thick) + 1))
        # [v6.14] 줄 머리 세로선: 노래 오선 왼쪽 끝에서 아래 타악기 한 줄까지 이어지는 가는 선(몽금포타령 —
        #   편집 화면에서 빠져 있었다). 오선 아래~타악기 줄 사이가 거의 다 잉크인 세로 열을 찾는다.
        info["sysline"] = None
        if xl is not None and info["perc"]:
            py = float(info["perc"][0])
            a_, b_ = int(bot + 0.3 * il), int(py - 0.3 * il)
            if b_ > a_:
                best = None
                for c in range(int(max(0, xl - 0.6 * il)), int(min(W, xl + 0.6 * il)) + 1):
                    fr = float(ink[a_:b_, c].mean())
                    if best is None or fr > best[1]:
                        best = (c, fr)
                if best and best[1] > 0.92:
                    info["sysline"] = (float(best[0]), float(top), py)
        if info["perc"] or info["boxes"]:
            out.append(info)
    return out


def _beam_height(gray_strip, il):
    ink = (gray_strip < 140).astype(np.uint8)
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(1.2 * il)), 1)))
    hist = np.zeros(int(il * 1.5) + 2, int)
    for x in range(0, hor.shape[1], 2):
        col = hor[:, x]
        d = np.diff(np.concatenate([[0], col, [0]]).astype(np.int8))
        L = np.where(d == -1)[0] - np.where(d == 1)[0]
        L = L[(L >= 0.28 * il) & (L <= 0.75 * il)]
        if L.size:
            np.add.at(hist, L, 1)
    if hist.sum() < 20:
        return None
    return int(np.argmax(hist))


def make_five_line_image(gray, info, bar_xs, ts, clef_x0):
    """한 줄 오선을 다섯 줄 오선처럼 꾸민 그림(페이지와 같은 크기, 나머지는 흰색)과 빔 두께를 돌려준다."""
    H, W = gray.shape[:2]
    il = info["il"]
    yl, x0, x1, th = info["perc"]
    ys = info["staff"]
    box_top = min([b[1] for b in info["boxes"]] or [H])
    ya = int(max(ys[4] + 0.5 * il, yl - 4.0 * il))
    yb = int(min(yl + 3.4 * il, box_top - 1.4 * il))
    canvas = np.full_like(gray, 255)
    canvas[ya:yb] = gray[ya:yb]
    # 국악식 박자표(숫자 + 음표) 지우기: 줄 왼쪽 첫 잉크 무리(뒤에 0.8칸 넘는 빈틈)
    strip = (canvas[ya:yb, x0:x1] < 140)
    r0, r1 = int(yl - ya - 3), int(yl - ya + 4)
    strip[max(0, r0):r1] = False
    cols = strip.any(axis=0)
    xs = np.nonzero(cols)[0]
    clusters, s0 = [], None
    for i_, c in enumerate(xs):
        if s0 is None:
            s0 = c
        if i_ + 1 == len(xs) or xs[i_ + 1] - c > 0.8 * il:
            clusters.append((int(s0), int(c)))
            s0 = None
    # 줄 머리의 세로줄·대괄호 조각(폭 1칸 미만)은 건너뛰고, 그다음 무리가 숫자+음표(폭 1~4칸)면 지운다
    lead = [c for c in clusters if c[0] < 14 * il]
    head_end = (clef_x0 - x0) + 3.3 * il               # 음자리표를 붙일 자리 — 그 안의 조각(대괄호 꺾쇠 등)은 지운다
    while lead and (lead[0][1] - lead[0][0] < 1.0 * il or lead[0][1] < head_end):
        # [v7.00] 보통 박자표(숫자 둘을 위아래로 쌓은 것: 폭 0.7~2.2칸, 줄 위아래로 1.2칸 넘게) — 자리를 적어 둔다
        a_, b_ = lead[0]
        if 0.7 * il <= b_ - a_ <= 2.2 * il:
            seg = strip[:, a_:b_ + 1]
            rows_ = np.nonzero(seg.any(axis=1))[0]
            if rows_.size and (yl - ya) - rows_.min() >= 1.2 * il and rows_.max() - (yl - ya) >= 1.2 * il \
                    and seg.mean() >= 0.18:
                info["ts_plain_x"] = x0 + (a_ + b_) / 2.0
                info["ts_plain_il"] = float(rows_.max() - rows_.min() + 1) / 4.0
                info["ts_plain_y"] = float(ya + (rows_.max() + rows_.min()) / 2.0)
        canvas[ya:yb, x0 + lead[0][0] - 2:x0 + lead[0][1] + 3] = 255
        lead.pop(0)
    if lead and 1.0 * il <= lead[0][1] - lead[0][0] <= 4 * il and len(clusters) > 3:
        a_, b_ = lead[0]
        canvas[ya:yb, x0 + a_ - 3:x0 + b_ + int(0.3 * il)] = 255
        info["ts_x"] = x0 + (a_ + b_) / 2.0
        r_ = np.nonzero(strip[:, a_:b_ + 1].any(axis=1))[0]
        if b_ - a_ <= 2.2 * il and (yl - ya) - r_.min() >= 1.2 * il and r_.max() - (yl - ya) >= 1.2 * il \
                and abs((yl - ya) * 2 - r_.min() - r_.max()) < 0.4 * il:        # 줄 위아래로 고른 숫자 둘(보통 박자표)
            info["ts_plain_il"], info["ts_plain_y"] = float(r_.max() - r_.min() + 1) / 4.0, float(ya + (r_.max() + r_.min()) / 2.0)
    beam = _beam_height(canvas[ya:yb], il)
    t = max(2, int(th))
    for k in (-2, -1, 0, 1, 2):
        y = int(round(yl + k * il))
        canvas[y - t // 2:y - t // 2 + t, x0:x1] = np.minimum(canvas[y - t // 2:y - t // 2 + t, x0:x1], 70)
    for bx in bar_xs or []:
        bx = int(round(bx))
        if x0 + il < bx <= x1 + 2:
            canvas[int(yl - 2 * il):int(yl + 2 * il) + 1, bx - 1:bx + 2] = 50
    # 음자리표: 같은 줄 노래 오선의 것을 옮겨 붙인다
    dy = int(round(yl - ys[2]))
    cx0 = int(clef_x0 + 0.15 * il)
    src = gray[int(ys[0] - 1.7 * il):int(ys[4] + 1.7 * il), cx0:cx0 + int(2.9 * il)]
    ty = int(ys[0] - 1.7 * il) + dy
    if ty >= 0 and ty + src.shape[0] <= H:
        dst = canvas[ty:ty + src.shape[0], cx0:cx0 + src.shape[1]]
        # 옮겨 붙일 자리의 오선은 다시 그렸으므로 음자리표 잉크만(오선 높이가 같아 겹친다)
        np.minimum(dst, src, out=dst)
    # 박자표는 그려 넣지 않는다 — 음자리표 옆의 큰 숫자를 Audiveris가 2/4로 잘못 읽고 넘치는 음을 버렸다.
    # 박자는 인식 뒤에 노래 줄의 것을 그대로 준다(_read_perc).
    canvas[:, :max(0, int(x0) - 1)] = 255              # 줄 왼쪽 바깥(대괄호)
    info['_dbg_canvas'] = canvas
    return canvas, beam


def read_boxes(gray, info):
    """네모 칸 → [{"rect": (x0,y0,x1,y1), "dividers": [x...], "items": [...]}]. items:
    ("ring", cx, cy, rx, ry) · ("ring_line", cx, cy, rx, ry, y0, y1) · ("bar", x0, y0, x1, y1) ·
    ("dot", cx, cy, r) · ("raw", x0, y0, 흑백 조각)"""
    il = info["il"]
    out = []
    for (x0, y0, x1, y1) in info["boxes"]:
        h = y1 - y0
        ink = (gray[y0:y1 + 1, x0:x1 + 1] < 150).astype(np.uint8)
        colfull = ink[3:-3].mean(axis=0) > 0.97
        xs = np.nonzero(colfull)[0]
        divs, grp = [], []
        for c in xs:
            if grp and c - grp[-1] > 1:
                divs.append((grp[0] + grp[-1]) / 2.0)
                grp = []
            grp.append(c)
        if grp:
            divs.append((grp[0] + grp[-1]) / 2.0)
        inner = ink.copy()
        inner[:4] = 0
        inner[-4:] = 0
        for dv in divs:
            inner[:, max(0, int(dv) - 2):int(dv) + 3] = 0
        items = _items(inner, gray[y0:y1 + 1, x0:x1 + 1], x0, y0, il)
        # 칸 위의 작은 표시((>) 등): 모양 그대로
        ya = int(y0 - 1.9 * il)
        up_ = (gray[ya:y0 - 3, x0:x1 + 1] < 150).astype(np.uint8)
        n, lab, st, _c = _ccs(cv2.dilate(up_, np.ones((3, int(0.5 * il)), np.uint8)), 8)
        for j in range(1, n):
            bx, by, bw, bh, ar = (int(v) for v in st[j])
            # 창 위쪽 끝에 걸린 조각은 위 가사 글자의 아랫부분이다(옹헤야) — 통째로 창 안에 든 작은 표시만
            if bw > 2.4 * il or bh < 0.3 * il or bh > 1.2 * il or by <= 0:
                continue
            piece = gray[ya + by:ya + by + bh, x0 + bx:x0 + bx + bw].copy()
            items.append(("raw", x0 + bx, ya + by, piece))
        out.append({"rect": (x0, y0, x1, y1), "dividers": [x0 + dv for dv in divs if 3 < dv < (x1 - x0) - 3],
                    "items": items})
    return out


def _items(inner, graybox, x0, y0, il):
    items = []
    n, lab, st, _c = _ccs(inner, 8)
    for j in range(1, n):
        bx, by, bw, bh, ar = (int(v) for v in st[j])
        if ar < 4:
            continue
        comp = (lab[by:by + bh, bx:bx + bw] == j).astype(np.uint8)
        cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = [cv2.boundingRect(c) for c, h_ in zip(cnts, hier[0]) if h_[3] >= 0 and cv2.contourArea(c) > 0.02 * il * il] \
            if hier is not None else []
        if holes:
            hx0 = min(q[0] for q in holes)
            hy0 = min(q[1] for q in holes)
            hx1 = max(q[0] + q[2] for q in holes)
            hy1 = max(q[1] + q[3] for q in holes)
            sw = max(1.0, (bw - (hx1 - hx0)) / 2.0)
            cx, cy = x0 + bx + (hx0 + hx1) / 2.0, y0 + by + (hy0 + hy1) / 2.0
            rx, ry = (hx1 - hx0) / 2.0 + sw / 2.0, (hy1 - hy0) / 2.0 + sw / 2.0
            if len(holes) >= 2 or bh > (hy1 - hy0) + 2 * sw + 0.2 * il:
                items.append(("ring_line", cx, cy, rx, ry, y0 + by, y0 + by + bh, sw))
            else:
                items.append(("ring", cx, cy, rx, ry, sw))
        elif bw <= 0.3 * il and bh > 1.5 * bw:
            items.append(("bar", x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh))
        elif bw <= 0.45 * il and bh <= 0.45 * il:
            items.append(("dot", x0 + bx + bw / 2.0, y0 + by + bh / 2.0, max(bw, bh) / 2.0))
        else:
            items.append(("raw", x0 + bx, y0 + by, graybox[by:by + bh, bx:bx + bw].copy()))
    return items


def attach(score, img, ctx, up=1.0):
    """page_builder가 부른다: 한 줄 타악기 오선·장구 네모 칸·긴 대괄호를 찾아 score에 붙인다. 반환: 알림 문구."""
    if getattr(_TL, "busy", False) or img is None:
        return []
    notes = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    f = float(up or 1.0)
    groups = ctx.get("staff_groups") or {}
    infos = find_layout(gray, groups, ctx.get("staff_left") or {}, f)
    if not infos:
        return []
    score.janggu_boxes, score.long_brackets, score.perc = [], [], []
    score.system_lines = []
    score.extra_scale = 1.0 / f                        # 그림 픽셀 → Audiveris 좌표(레이아웃이 sx·sy를 곱한다)
    for info in infos:
        if info["boxes"]:
            score.janggu_boxes += read_boxes(gray, info)
        if info["bracket"]:
            score.long_brackets.append(info["bracket"])
        if info.get("sysline"):
            score.system_lines.append(info["sysline"])
    if score.janggu_boxes:
        notes.append(f"장구 장단 네모 칸 {len(score.janggu_boxes)}개를 읽어 그렸습니다")
        _marks_over_boxes(score, gray, 1.0 * (infos[0].get("il") or 24.0 * f))        # [v9.73]
        nv = _drop_box_voltas(score, f)
        if nv:
            notes.append("장구 장단 네모 칸의 테두리를 볼타(1. 2.)로 읽은 것을 지웠습니다: " + ", ".join(f"{q}마디" for q in nv))
    for info in infos:
        if not info["perc"]:
            continue
        try:
            sub = _read_perc(score, gray, info, ctx, f)
        except Exception:
            sub = None
        if sub is not None:
            score.perc.append(sub)
    if score.perc:
        n_ = sum(len(p["score"].measures) for p in score.perc)
        notes.append(f"한 줄 타악기 오선 {len(score.perc)}줄({n_}마디)을 읽었습니다")
    return notes


def _drop_box_voltas(score, f):
    """[v9.73] 볼타 상자가 장구 장단 네모 칸과 겹치면 칸의 테두리를 볼타로 읽은 것이다(한오백년 2·3마디). 반환: 지운 마디 번호들."""
    out = []
    for m in score.measures:
        yy = getattr(m, "ending_ys", None)
        if not getattr(m, "ending", None) or not yy:
            continue
        y0, y1 = min(yy) * f, max(yy) * f
        for b in score.janggu_boxes:
            _x0, by0, _x1, by1 = b["rect"]
            if min(y1, by1) - max(y0, by0) > 0.6 * (y1 - y0):
                m.ending, m.ending_ys, m.ending_cont = None, None, False
                out.append(m.number)
                break
    return out


def _marks_over_boxes(score, gray, il):
    """[v9.73] 네모 칸 바로 위에 작게 찍힌 '(>)' 같은 표시 — 괄호·쐐기 세 조각이 붙어 선 것만 그림 그대로 옮긴다(한오백년)."""
    H, W = gray.shape[:2]
    for b in score.janggu_boxes:
        x0, y0, x1, _y1 = (int(v) for v in b["rect"])
        h = b["rect"][3] - b["rect"][1]
        ya, yb = int(max(0, y0 - 0.62 * h)), int(y0 - 2)
        if yb - ya < 6:
            continue
        n, _l, st, _c = cv2.connectedComponentsWithStats((gray[ya:yb, x0:min(W, x1)] < 140).astype(np.uint8), connectivity=8)
        cs = sorted((tuple(int(v) for v in st[j][:4]) for j in range(1, n) if st[j][3] >= 0.12 * h), key=lambda c: c[0])
        for p, q, r in zip(cs, cs[1:], cs[2:]):
            if p[1] == 0 or r[1] == 0 or not (p[2] < 0.5 * p[3] and r[2] < 0.5 * r[3] and abs(p[3] - r[3]) <= 0.25 * p[3]
                                              and abs(p[1] - r[1]) <= 0.2 * p[3] and q[2] > 0.8 * q[3]):
                continue
            if not (0 <= q[0] - p[0] - p[2] < 0.25 * h and 0 <= r[0] - q[0] - q[2] < 0.25 * h and p[1] <= q[1] + 2 and q[1] + q[3] <= p[1] + p[3] + 2):
                continue
            t, u = min(p[1], q[1], r[1]), max(p[1] + p[3], q[1] + q[3], r[1] + r[3])
            b["items"].append(("raw", x0 + p[0], ya + t, gray[ya + t:ya + u, x0 + p[0]:x0 + r[0] + r[2]].copy()))


def _read_perc(score, gray, info, ctx, f):
    from omr_bridge import audiveris_runner as ar
    from omr_bridge.document_adapter import run_document
    from omr_bridge.page_builder import build_page
    sid = info["line"]
    bar_xs = [x * f for x in ((ctx.get("barlines") or {}).get(sid) or [])]
    xl = ((ctx.get("staff_left") or {}).get(sid) or info["perc"][1] / f) * f
    ts = (int(score.beats), int(score.beat_type))
    canvas, beam = make_five_line_image(gray, info, bar_xs, ts, xl)
    d = tempfile.mkdtemp(prefix="sprouty_perc_")
    png = os.path.join(d, "perc.png")
    ok_, buf = cv2.imencode(".png", canvas)
    if not ok_:
        return None
    with open(png, "wb") as fh:
        fh.write(buf.tobytes())
    bh = beam if beam else int(round(0.42 * info["il"]))
    _TL.busy = True
    try:
        with ar.extra_options(["-option", f"{ar.BEAM_OPTION_KEY}={bh}"]):    # [v6.82] 이 스레드에만
            doc = run_document(png)
            pm = build_page(doc, sheet=1)
    finally:
        _TL.busy = False
    sub = pm.score
    sub.one_line = True
    sub.beats, sub.beat_type, sub.time_sig_known = ts[0], ts[1], True
    sub.ts_symbol = None
    for m in sub.measures:
        m.target_capacity = None
        m.time_sig_change = None
        m.ts_printed = None
    if not sub.measures:
        return None
    for m in sub.measures:
        for e in m.elements:
            if e.kind == "note":
                cy = (e.src_bbox[1] + e.src_bbox[3] / 2.0) if e.src_bbox else None
                up_side = (cy is not None and cy < info["perc"][0] / 1.0) if cy is not None else (e.octave >= 5)
                # [v7.00] 머리가 줄 위에 얹힌(줄 가운데) 음은 원본 기둥 방향을 따른다(Sorry Sorry 컵타 줄: 기둥이 모두 위)
                st_ = getattr(e, "src_stem", None)
                if cy is not None and st_ and abs(cy - info["perc"][0]) <= 0.3 * info["il"]:
                    up_side = (cy - st_[1]) > (st_[2] - cy)
                e.perc_side = "up" if up_side else "down"
                e.stem_dir_img = e.perc_side
    lay_args = dict(staves_by_system=pm.by_sys, sx=pm.sx, sy=pm.sy, barlines=pm.barlines,
                    staff_groups=pm.staff_groups, staff_left_by_line=pm.staff_left,
                    staff_clefs=pm.staff_clefs, staff_parts=pm.staff_parts)
    # [v7.00] 노래 오선의 마디줄이 이 줄까지 내려와 있으면(원본 잉크로 확인) 그 자리를 적어 둔다 — 그릴 때 잇는다
    long_bars = []
    try:
        yb0, yb1 = int(info["staff"][4] + 0.5 * info["il"]), int(info["perc"][0] - 0.3 * info["il"])
        if yb1 - yb0 > info["il"]:
            for bx in bar_xs:
                c = int(round(bx))
                if 2 <= c < gray.shape[1] - 2 and (gray[yb0:yb1, c - 2:c + 3] < 140).any(axis=1).mean() >= 0.85:
                    long_bars.append(float(bx))
    except Exception:
        long_bars = []
    return {"score": sub, "lay_args": lay_args, "y": info["perc"][0], "x0": info["perc"][1], "x1": info["perc"][2],
            "il": info["il"], "line": sid, "ts_x": info.get("ts_x"), "ts_symbol": getattr(score, "ts_symbol", None),
            "ts_plain_x": info.get("ts_plain_x"), "ts_plain_il": info.get("ts_plain_il"), "ts_plain_y": info.get("ts_plain_y"), "ts": ts, "long_bars": long_bars, "staff_bot": info["staff"][4]}
