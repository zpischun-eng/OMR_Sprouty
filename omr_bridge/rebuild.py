# omr_bridge/rebuild.py
"""[v10.05] 마디 다시 읽기 — 겹쳐 보았더니 음표가 남거나 어긋난 마디의 한 보표를 원본 그림에서 처음부터 다시 읽는다.

머리(꽉 찬 것·속 빈 것) → 기둥 → 화음 → 꼬리·빔·점 → 성부 순서로 짜 맞추고, 박자가 꼭 맞을 때만 후보로 낸다.
받아들일지는 부른 쪽(selfcheck)이 다시 그려 보고 정한다: 원본과의 차이가 줄 때만 쓰고 아니면 되돌린다.
이미 읽은 음은 자리로 짝지어 그대로 살린다(아티큘레이션·가사·이음줄 유지)."""
import itertools

import cv2
import numpy as np

_DARK = 140
DEBUG = False


def _il(ys):
    return (ys[4] - ys[0]) / 4.0


def _runs(v):
    out, s = [], None
    for i, q in enumerate(list(v) + [False]):
        if q and s is None:
            s = i
        elif not q and s is not None:
            out.append((s, i))
            s = None
    return out


def _glyph(cp, size):
    from PIL import Image, ImageDraw
    from score import smufl
    f = smufl.get_font(smufl.size_for_staff_space(size))
    if f is None:
        return None
    bb = f.getbbox(cp, anchor="ls")
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    im = Image.new("L", (int(w) + 1, int(h) + 1), 0)
    ImageDraw.Draw(im).text((-bb[0], -bb[1]), cp, fill=255, font=f, anchor="ls")
    return np.asarray(im) > 127


def find_heads(gray, ys, x0, x1, size=1.0):
    """[(cx, cy, 계단, 속 빔?, w, h)] — 계단은 맨 윗줄 0, 아래로 반 칸마다 +1."""
    il = _il(ys)
    H, W = gray.shape[:2]
    full, half = _glyph("\uE0A4", il * size), _glyph("\uE0A3", il * size)
    if full is None:
        return []
    ink = (gray < _DARK).astype(np.float32)
    er = cv2.erode(full.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    h, w = full.shape
    hh, hw = half.shape
    fill = cv2.morphologyEx(half.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((h, h), np.uint8)) > 0
    hole = cv2.erode((fill & ~half).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    rim = cv2.erode(half.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    cand = []
    for p in range(-9, 18):
        cy0 = ys[0] + p * il / 2.0
        for dy in (-1, 0, 1):
            for tpl_kind in (False, True):
                tw, th = (hw, hh) if tpl_kind else (w, h)
                top = int(round(cy0 - th / 2.0)) + dy
                xa, xb = int(max(0, x0 - tw / 2.0)), int(min(W, x1 + tw / 2.0))
                if top < 0 or top + th > H or xb - xa <= tw:
                    continue
                strip = ink[top:top + th, xa:xb]
                if not tpl_kind:
                    s = cv2.matchTemplate(strip, er.astype(np.float32), cv2.TM_CCORR)[0] / er.sum()
                    for i in np.nonzero(s >= 0.965)[0]:
                        cand.append((float(s[i]), xa + i + tw / 2.0, top + th / 2.0, p, False, tw, th))
                else:
                    s = cv2.matchTemplate(strip, rim.astype(np.float32), cv2.TM_CCORR)[0] / max(1, rim.sum())
                    hm = hole.copy()
                    for y in ys:                              # 속을 지나는 오선 줄은 세지 않는다
                        r = int(round(y)) - top
                        if -3 < r < th + 3:
                            hm[max(0, r - 2):max(0, r + 3)] = False
                    if hm.sum() < 6:
                        continue
                    q = 1 - cv2.matchTemplate(strip, hm.astype(np.float32), cv2.TM_CCORR)[0] / hm.sum()
                    for i in np.nonzero((s >= 0.82) & (q >= 0.74))[0]:
                        cand.append((float(s[i] + q[i]) / 2.0, xa + i + tw / 2.0, top + th / 2.0, p, True, tw, th))
    out = []
    for c in sorted(cand, key=lambda t: (-t[0])):
        _s, cx, cy, p, hol, tw, th = c
        if any(abs(cx - o[0]) < 0.75 * tw and abs(cy - o[1]) < 0.36 * il for o in out):
            continue
        # 양옆이 모두 이어진 잉크면 빔·굵은 획이다
        ya, yb = int(cy - 0.15 * il), int(cy + 0.15 * il) + 1
        ln = min(abs(cy - y) for y in ys) < 0.2 * il
        if ln:
            ya, yb = int(cy - 0.38 * il), int(cy - 0.16 * il) + 1
        side = [float(ink[ya:yb, int(cx + s_ * (tw / 2.0 + 0.22 * il)) - 1:int(cx + s_ * (tw / 2.0 + 0.22 * il)) + 2].mean()) for s_ in (-1, 1)
                if 1 <= cx + s_ * (tw / 2.0 + 0.22 * il) < W - 2]
        if len(side) == 2 and min(side) > 0.6:
            continue
        out.append((cx, cy, p, hol, tw, th))
    # 붙어 선 검은 머리들 사이에 생긴 가짜(반 칸 간격으로 셋이 이어짐)는 가운데를 버린다
    keep = []
    for o in out:
        near = [q for q in out if q is not o and abs(q[0] - o[0]) < 0.3 * il and abs(q[2] - o[2]) == 1]
        if len(near) == 2 and not o[3]:
            continue
        keep.append(o)
    return sorted(keep)


def _stem_of(gray, hd, il, up):
    """이 머리에 붙은 기둥 (x, y위, y아래) 또는 None."""
    H, W = gray.shape[:2]
    cx, cy, _p, _hol, w, _h = hd
    xs = np.arange(int(cx + 0.32 * w), int(cx + 0.66 * w) + 1) if up else np.arange(int(cx - 0.66 * w), int(cx - 0.32 * w) + 1)
    best = None
    for x in xs:
        if not 2 <= x < W - 2:
            continue
        y = int(cy - 0.45 * il) if up else int(cy + 0.45 * il)
        st, gap = -1 if up else 1, 0
        end = y
        while 0 <= y < H and gap <= 1:
            if gray[y, x] < 190:
                end, gap = y, 0
            else:
                gap += 1
            y += st
        L = abs(end - cy)
        if L < 1.9 * il or L > 17 * il:
            continue
        if L > 9 * il:                                       # [v10.30] 넓게 벌어진 분산화음의 아주 긴 기둥(내 여자라니까 12마디 — 13칸): 끝에 빔이 있을 때만(마디선이 아니게)
            yt = slice(*sorted((int(end - st * 0.1 * il), int(end - st * 0.45 * il))))
            if max((gray[yt, min(W - 1, max(0, int(x + s * 0.45 * il)))] < _DARK).mean() for s in (-1, 1)) < 0.8:
                continue
        mid = slice(*sorted((int(cy + st * 0.9 * il), int(cy + st * 1.7 * il))))
        side = [(gray[mid, min(W - 1, max(0, int(x + s * 0.25 * il)))] < _DARK).mean() for s in (-1, 1)]
        if min(side) > 0.5:
            continue
        d = float((255 - gray[mid, x].astype(float)).mean())
        if best is None or (round(L / il, 1), d) > best[0]:
            best = ((round(L / il, 1), d), (float(x), float(min(end, cy)), float(max(end, cy))))
    return best[1] if best else None


def _dot(gray, hd, il, stem_up):
    H, W = gray.shape[:2]
    cx, cy, _p, _h, w, _hh = hd
    x0, x1 = int(cx + 0.5 * w + 0.12 * il), int(min(W, cx + 0.5 * w + 1.35 * il))
    y0, y1 = int(max(0, cy - 1.4 * il)), int(min(H, cy + 0.95 * il))
    if x1 - x0 < 3:
        return None
    k, _l, st, c = cv2.connectedComponentsWithStats((gray[y0:y1, x0:x1] < _DARK).astype(np.uint8), connectivity=8)
    for j in range(1, k):
        x, y, bw, bh, ar = st[j]
        if 0.24 * il <= bw <= 0.6 * il and 0.24 * il <= bh <= 0.6 * il and ar > 0.65 * bw * bh and x > 0 and x + bw < x1 - x0 and -1.05 * il < y0 + c[j][1] - cy < 0.8 * il:
            return float(x0 + c[j][0]), float(y0 + c[j][1])
    return None


def _dot2(gray, d1, il):
    """첫 점 오른쪽 1.15칸 안에 같은 높이로 선 둘째 점까지의 거리(겹점) 또는 None."""
    d = _dot(gray, (d1[0], d1[1], 0, False, 0.45 * il, il), il, True)
    return d[0] - d1[0] if d and abs(d[1] - d1[1]) < 0.14 * il and 0.45 * il < d[0] - d1[0] < 1.15 * il else None


def _strokes(gray, ch, il, side):
    """기둥 끝에서 머리 쪽으로 훑어 빔 줄 수(한쪽 옆)."""
    x, y0, y1 = ch["stem"]
    H, W = gray.shape[:2]
    hy = min(h[1] for h in ch["heads"]) if ch["up"] else max(h[1] for h in ch["heads"])
    a, b = (int(y0 - 0.35 * il), int(min(hy - 0.65 * il, y0 + 2.7 * il))) if ch["up"] else (int(max(hy + 0.65 * il, y1 - 2.7 * il)), int(y1 + 0.35 * il))
    a, b = max(0, a), min(H, b)
    cn = []
    for f in (0.3, 0.42):
        xx = int(x + side * f * il)
        if 0 <= xx < W and b > a:
            # [v10.40] 촘촘한 16분에서 옆 음의 짧은 빔 토막이 여기까지 뻗어 있을 수 있다 — 이 기둥에 붙은 것만
            x3 = [v for v in (int(round(x + side * g * il)) for g in (0.1, 0.16, 0.22)) if 0 <= v < W]
            cn.append(sum(1 for r in _runs(gray[a:b, xx] < _DARK) if 0.28 * il <= r[1] - r[0] <= 0.85 * il
                          and all(_joins(gray, v, a + r[0], a + r[1]) for v in x3)))
    return min(cn) if cn else 0


def _joined(gray, a, b, il):
    """두 기둥 끝이 빔으로 이어졌는가."""
    ta, tb = (a["stem"][1], b["stem"][1]) if a["up"] else (a["stem"][2], b["stem"][2])
    s = 1 if a["up"] else -1
    t = np.linspace(0.05, 0.95, 40)
    xs, ys = a["stem"][0] + (b["stem"][0] - a["stem"][0]) * t, ta + (tb - ta) * t + s * 0.25 * il
    H, W = gray.shape[:2]
    ok = [gray[int(min(H - 1, max(0, y))), int(min(W - 1, max(0, x)))] < _DARK for x, y in zip(xs, ys)]
    return np.mean(ok) >= 0.92


def glyph_heads(glyphs, ys, x0, x1, ylim=None, dy=0.45, size=1.0):
    """[v10.10] PDF 음악 글꼴에서 읽은 머리 — find_heads와 같은 꼴 [(cx, cy, 계단, 속 빔?, w, h)] 과 온음표 [(…)]."""
    il = _il(ys)
    out, whole = [], []
    for g in glyphs:
        if g["key"] not in ("head", "half", "whole", "xhead") or g["size"] < 0.85 * min(1.0, size):
            continue
        cx, cy = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0
        if not x0 <= cx <= x1 or not ys[0] - 5.2 * il <= cy <= ys[4] + 5.2 * il or (ylim and not ylim[0] < cy < ylim[1]):
            continue
        p = (cy - ys[0]) / (il / 2.0)
        if abs(p - round(p)) > dy:
            continue
        if any(abs(q[0] - cx) < 0.25 * il and abs(q[1] - cy) < 0.25 * il for q in out + whole):      # 두 성부가 같은 머리를 두 번 찍은 것(감기)
            continue
        (whole if g["key"] == "whole" else out).append((cx, cy, int(round(p)), g["key"] in ("half", "whole"), g["x1"] - g["x0"], g["y1"] - g["y0"]))
    return sorted(out), sorted(whole)


def _line_thickness(gray, ys, x0, x1):
    """오선 줄의 굵기(화소, 가운데값)."""
    v = []
    for x in np.linspace(max(0, x0), min(gray.shape[1] - 1, x1), 24).astype(int):
        for y in ys:
            c = gray[max(0, int(y) - 12):int(y) + 13, x] < _DARK
            k = min(12, int(y))
            if k < len(c) and c[k]:
                a = b = k
                while a > 0 and c[a - 1]:
                    a -= 1
                while b < len(c) - 1 and c[b + 1]:
                    b += 1
                v.append(b - a + 1)
    return min(float(np.median(v)), 0.25 * _il(ys)) if v else 3.0      # [v10.30] 연한 회색 오선은 안 잡히고 음표만 잡혀 두껍게 나온다


def _ink_flags(gray, c, il, lt):
    """[v10.10] 꼬리 수: 기둥 끝에서 가장 가까운 머리 앞까지, 기둥 바로 오른쪽의 잉크 토막(오선보다 두꺼운 것)만 센다.
    (굵은 오선·화음 안쪽 머리를 꼬리로 세어 4분음표 화음이 8분이 되던 것 — 눈의 꽃)"""
    x, y0, y1 = c["stem"]
    H, W = gray.shape[:2]
    if c["up"]:
        a, b = int(y0 - 0.2 * il), int(min(min(h[1] for h in c["heads"]) - 0.6 * il, y0 + 2.4 * il))
    else:
        a, b = int(max(max(h[1] for h in c["heads"]) + 0.6 * il, y1 - 2.4 * il)), int(y1 + 0.2 * il)
    a, b = max(0, a), min(H, b)
    cn = []
    for f in (0.22, 0.32, 0.45):
        xx = int(x + f * il)
        if 0 <= xx < W and b > a:
            cn.append(sum(1 for r in _runs(gray[a:b, xx] < _DARK) if r[1] - r[0] >= max(0.2 * il, lt + 0.1 * il)))
    return sorted(cn)[len(cn) // 2] if cn else 0


def _glyph_flag(glyphs, c, il):
    """[v10.10] 이 기둥 끝에 찍힌 꼬리 글자의 개수. 음악 글꼴이 없으면 None."""
    if not glyphs:
        return None
    x, y0, y1 = c["stem"]
    end = y0 if c["up"] else y1
    for g in glyphs:
        if g["key"].startswith("flag") and g["key"].endswith("u" if c["up"] else "d") and abs(g["x0"] - x) < 0.35 * il \
                and abs((g["y0"] if c["up"] else g["y1"]) - end) < 0.9 * il:
            return {"flag8": 1, "flag16": 2, "flag32": 3}[g["key"][:-1]]
    return 0                                             # 꼬리도 글자다 — 없으면 꼬리가 없는 것(빔이 아니면 4분음표)


def _own_stem(gray, hd, heads, st, il, up):
    """기둥 st가 이 머리(또는 같은 화음의 머리)에서 끝나는가. 머리를 지나 계속 뻗으면 끝에 다른 머리가 있어야 한다."""
    if not st:
        return False
    H, W = gray.shape[:2]
    x, y, s_, gap = int(round(st[0])), int(hd[1]), 1 if up else -1, 0
    end = y
    while 0 <= y < H and gap <= 2 and abs(y - hd[1]) < 17 * il:
        if gray[y, max(0, x - 1):x + 2].min() < _DARK:
            end, gap = y, 0
        else:
            gap += 1
        y += s_
    if abs(end - hd[1]) < 0.85 * il:
        return True
    # 같은 자리에 선 두 성부(2도·3도): 한 줄로 이어진 기둥의 저쪽 반은 다른 성부의 것이다(거짓말 36마디)
    if any(h is not hd and abs(h[1] - hd[1]) < 1.1 * il and abs(h[0] + (-0.5 if up else 0.5) * h[4] - st[0]) < 0.3 * il for h in heads):
        return True
    return any(abs(h[1] - end) < 0.85 * il and abs(abs(h[0] - st[0]) - h[4] / 2.0) < 0.3 * il for h in heads if h is not hd)


def ink_rests(gray, ys, x0, x1, busy):
    """[v10.10] 그림뿐인 악보의 쉼표(4분·8분·16분)를 모양으로 찾는다 — 제자리(오선 가운데)에 있고 옆이 비어 있을 때만. [(key, x0, y0, x1, y1)]"""
    il = _il(ys)
    out = []
    ink = (gray < _DARK).astype(np.uint8)
    ya, yb = int(max(0, ys[0] - 0.2 * il)), int(min(gray.shape[0], ys[4] + 0.2 * il))
    xa, xb = int(max(0, x0)), int(min(gray.shape[1], x1))
    if xb - xa < 1.5 * il:
        return []
    win = ink[ya:yb, xa:xb].astype(np.float32)
    lines = np.zeros(win.shape[0], bool)
    for y in ys:
        lines[max(0, int(round(y)) - ya - 2):int(round(y)) - ya + 3] = True
    for key, cp in (("rest4", "\uE4E5"), ("rest8", "\uE4E6"), ("rest16", "\uE4E7")):
        g = _glyph(cp, il)
        if g is None:
            continue
        g = g.astype(np.uint8)
        y_, x_ = np.nonzero(g)
        g = g[y_.min():y_.max() + 1, x_.min():x_.max() + 1]
        for sc in (0.92, 1.0, 1.08):
            t = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
            th, tw = t.shape
            if th >= win.shape[0] or tw >= win.shape[1]:
                continue
            core = cv2.erode(t, np.ones((3, 3), np.uint8)).astype(np.float32)
            pad = max(2, int(0.18 * il))
            far = 1 - cv2.dilate(cv2.copyMakeBorder(t, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=0), np.ones((5, 5), np.uint8)).astype(np.float32)
            if core.sum() < 8 or far.shape[1] >= win.shape[1]:
                continue
            c0 = (ys[2] - ya) - th / 2.0
            for top in range(int(max(0, c0 - 0.7 * il)), int(min(win.shape[0] - th, c0 + 0.7 * il)) + 1, 2):
                strip = win[top:top + th]
                f = far.copy()
                f[lines[top:top + th]] = 0
                if f.sum() < 8:
                    continue
                a = cv2.matchTemplate(strip, core, cv2.TM_CCORR)[0] / core.sum()
                b = cv2.matchTemplate(strip, f, cv2.TM_CCORR)[0] / f.sum()
                m = min(len(a) - pad, len(b))
                for i in np.nonzero((a[pad:pad + m] > 0.86) & (b[:m] < 0.10))[0]:
                    out.append((float(a[pad + i] - 2 * b[i]), key, xa + pad + i, ya + top, xa + pad + i + tw, ya + top + th))
    keep = []
    for q in sorted(out, reverse=True):
        if all(abs((q[2] + q[4]) / 2.0 - (k[2] + k[4]) / 2.0) > 0.9 * il for k in keep) and not any(q[2] - 0.2 * il < bx < q[4] + 0.2 * il for bx in busy):
            keep.append(q)
    return [q[1:] for q in keep]


def read_staff(gray, ys, x0, x1, size=1.0, ylim=None, glyphs=None, own=True):
    """[{heads, stem, up, base, dotted, dot_x, beam}] 또는 None(확실히 읽지 못함)."""
    from .ink_check import _flag_strokes
    from types import SimpleNamespace
    il = _il(ys)
    lt = _line_thickness(gray, ys, x0, x1)
    whole = []
    if glyphs:
        heads, whole = glyph_heads(glyphs, ys, x0, x1, ylim, size=size)
        size = 1.0
    else:
        heads = find_heads(gray, ys, x0, x1, size)
    for z_ in ((1.1, 1.2) if size < 0.95 else ()):          # 작은 음표는 흰 머리가 검은 머리만큼 작지 않을 수 있다
        heads += [h for h in find_heads(gray, ys, x0, x1, size * z_) if not any(abs(h[0] - q[0]) < 0.75 * il and abs(h[1] - q[1]) < 0.36 * il for q in heads)]
        heads.sort()
    if ylim:                                             # 위아래 보표에 딸린 음은 뺀다
        heads = [h for h in heads if ylim[0] < h[1] < ylim[1]]
    if (not heads and not whole) or len(heads) > 60:
        return None
    wh = []                                              # 온음표(기둥 없음): 한 자리에 선 것끼리 한 화음
    for h in whole:
        if wh and abs(wh[-1]["heads"][0][0] - h[0]) < 1.75 * il:
            wh[-1]["heads"].append(h)
            wh[-1]["stem"] = (wh[-1]["stem"][0], min(wh[-1]["stem"][1], h[1]), max(wh[-1]["stem"][2], h[1]))
        else:
            wh.append({"heads": [h], "stem": (h[0], h[1], h[1]), "up": True, "base": 1, "beam": None, "dotted": False, "dot_x": None})
    for c in wh:
        dx = [q for q in (_dot(gray, h, il, True) for h in c["heads"]) if q]
        c["dotted"], c["dot_x"] = bool(dx), (dx[0] if dx else None)
        lo_ = ys[2]
        c["up"] = sum(h[1] for h in c["heads"]) / len(c["heads"]) < lo_ if heads else True
    if not heads:
        return [wh], []
    opts = []
    for hd in heads:
        u, d = _stem_of(gray, hd, il, True), _stem_of(gray, hd, il, False)
        if own:                                           # 옆 음의 긴 기둥이 스쳐 지나가는 것(분산화음 — 아시나요)을 가린다
            u, d = (u if _own_stem(gray, hd, heads, u, il, True) else None), (d if _own_stem(gray, hd, heads, d, il, False) else None)
        opts.append([q for q in (("u", u), ("d", d)) if q[1]])
    # 기둥 없는 머리는 화음의 반대쪽에 붙은 머리(2도)일 수 있다 — 여기서는 버리지 않고 물러난다
    lone = [h for h, o in zip(heads, opts) if not o]
    heads2, opts2 = [h for h, o in zip(heads, opts) if o], [o for o in opts if o]
    if lone:                                  # 화음의 기둥 반대쪽에 붙은 머리(2도)
        left = []
        for h in lone:
            k = next((i for i, (q, o) in enumerate(zip(heads2, opts2)) if abs(q[2] - h[2]) == 1 and 0.7 * il < abs(q[0] - h[0]) < 1.6 * il and q[3] == h[3]
                      and any((h[0] > q[0]) == (d == "u") for d, _s in o)), None)
            if k is None:
                left.append(h)
            else:
                heads2.append(h)
                opts2.append([(d, s_) for d, s_ in opts2[k] if (h[0] > heads2[k][0]) == (d == "u")][:1])
        lone = left
        o_ = sorted(range(len(heads2)), key=lambda i: heads2[i])
        heads2, opts2 = [heads2[i] for i in o_], [opts2[i] for i in o_]
    if not heads2:
        return None
    amb = [i for i, o in enumerate(opts2) if len(o) == 2]
    if len(amb) > 14:
        return None
    if len(amb) <= 4:
        picks = itertools.product((0, 1, 2), repeat=len(amb))
    else:                                                # [v10.20] 1절·2절의 리듬이 달라 머리마다 기둥이 위아래로 달린 노래 줄(감기 18마디): 모두 두 성부로 보고 하나둘만 바꿔 본다
        picks = [(2,) * len(amb)] + [tuple(k if j == i else 2 for j in range(len(amb))) for i in range(len(amb)) for k in (0, 1)]
        if len(amb) <= 7:
            picks += [tuple({i: a, i2: b}.get(j, 2) for j in range(len(amb))) for i in range(len(amb)) for i2 in range(i) for a in (0, 1) for b in (0, 1)]
    res = []
    for pick in picks:
        ch = []
        sel = dict(zip(amb, pick))
        for i, (hd, o) in enumerate(zip(heads2, opts2)):
          for k, st in (o if sel.get(i, 0) == 2 else [o[sel.get(i, 0)]]):      # 2 = 두 성부가 함께 쓰는 머리(기둥이 위아래로 모두 있음)
            c = next((c for c in ch if c["up"] == (k == "u") and abs(c["stem"][0] - st[0]) < 0.22 * il
                      and (abs(c["stem"][1] - st[1]) < 0.4 * il if k == "u" else abs(c["stem"][2] - st[2]) < 0.4 * il)), None)
            if c is None:
                ch.append({"heads": [hd], "stem": st, "up": k == "u"})
            else:
                c["heads"].append(hd)
                c["stem"] = (c["stem"][0], min(c["stem"][1], st[1]), max(c["stem"][2], st[2]))
        if any(len({h[3] for h in c["heads"]}) > 1 for c in ch):
            continue                                       # 한 기둥에 검은 머리와 흰 머리가 섞이면 잘못 나눈 것
        ch.sort(key=lambda c: c["stem"][0])
        for c in ch:
            c["base"], c["beam"] = (2 if c["heads"][0][3] else 4), None
        gid = 0
        for up in (True, False):
            g = [c for c in ch if c["up"] == up and c["base"] == 4]
            for a, b in zip(g, g[1:]):
                if b["stem"][0] - a["stem"][0] > 0.6 * il and _joined(gray, a, b, il):
                    if a["beam"] is None:
                        gid += 1
                        a["beam"] = gid
                    b["beam"] = a["beam"]
        for c in ch:
            if c["base"] != 4:
                continue
            if c["beam"] is not None:
                k = max(_strokes(gray, c, il, -1), _strokes(gray, c, il, 1))
                c["base"] = 4 * 2 ** min(3, max(1, k))
            else:
                e = SimpleNamespace(src_stem=c["stem"], src_bbox=(c["heads"][0][0] - 0.6 * il, (max if c["up"] else min)(h[1] for h in c["heads"]) - 0.5 * il, 1.2 * il, il))
                fl = _glyph_flag(glyphs, c, il)
                c["base"] = 4 * 2 ** min(3, fl) if fl is not None else 4 * 2 ** min(2, _flag_strokes(gray, e, il) or 0, _ink_flags(gray, c, il, lt))
        for c in ch:
            dx = [_dot(gray, h, il, c["up"]) for h in c["heads"]]
            dx = [q for q in dx if q is not None]
            c["dotted"], c["dot_x"] = bool(dx), (dx[0] if dx else None)
            c["gap2"] = next((q for q in (_dot2(gray, d_, il) for d_ in dx) if q), None)
        if wh:
            ch = sorted(ch + [dict(c) for c in wh], key=lambda c: c["stem"][0])
        res.append(ch)
    return res, lone


def _len(base, dotted):
    return 4.0 / base * (1.5 if dotted else 1.0)


def _clen(c):
    return 4.0 / c["base"] * (1.75 if c.get("gap2") else 1.5 if c["dotted"] else 1.0) * (2.0 / 3.0 if c.get("tup") else 1.0)


def _mark_triplets(ch, glyphs, ys, il, lim, rests=()):
    """[v10.10] 셋잇단 3이 가운데에 선 화음들(같은 기둥 방향, 짧은 음 셋의 길이)에 표시한다. 겹치거나 못 찾은 3이 있으면 False."""
    for g in glyphs or []:
        if g["key"] not in ("tup3", "text3"):
            continue
        tx, ty = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0
        if not lim[0] < ty < lim[1] or not ch or not min(c["stem"][0] for c in ch) < tx < max(c["stem"][0] for c in ch) + il:
            continue
        best = None
        for up in (True, False):
            q = sorted((c for c in ch if c["up"] == up and c["base"] > 1), key=lambda c: c["stem"][0])
            for i in range(len(q)):
                for k in (2, 3, 4):
                    r = q[i:i + k]
                    if len(r) < k or any(c.get("tup") for c in r):
                        continue
                    ls = [_len(c["base"], c["dotted"]) for c in r]
                    if abs(sum(ls) - 3 * min(ls)) > 0.001 or len({c["beam"] for c in r}) > (1 if r[0]["beam"] is not None else 3):
                        continue
                    hx = [sum(h[0] for h in c["heads"]) / len(c["heads"]) for c in r]
                    d = min(abs((hx[0] + hx[-1]) / 2.0 - tx), abs((r[0]["stem"][0] + r[-1]["stem"][0]) / 2.0 - tx))
                    tip = r[0]["stem"][1] if up else r[0]["stem"][2]
                    d += 0.0 if (ty < tip) == up else 0.3 * il
                    if d < 1.2 * il and (best is None or d < best[0]):
                        best = (d, r)
        if best is None:                                     # [v10.50] 쉼표가 낀 셋잇단(바보 37마디: 8분쉼표 + 8분음표 둘, 3이 쉼표 위와 음표 위에 따로)
            seq = sorted([(sum(h[0] for h in c["heads"]) / len(c["heads"]), _len(c["base"], c["dotted"]), c, None) for c in ch if c["base"] > 1]
                         + [(r.src_bbox[0] + r.src_bbox[2] / 2.0, r.quarter_length(), None, r) for r in rests if not r.in_triplet], key=lambda t: t[0])
            hit = None
            for i in range(len(seq)):
                for k in (2, 3):
                    q = seq[i:i + k]
                    ns, rs = [t for t in q if t[2] is not None], [t for t in q if t[3] is not None]
                    if len(q) < k or not ns or not rs or any(t[2].get("tup") for t in ns) or abs(sum(t[1] for t in q) - 3 * min(t[1] for t in q)) > 0.001:
                        continue
                    d = min([abs((q[0][0] + q[-1][0]) / 2.0 - tx), abs((ns[0][0] + ns[-1][0]) / 2.0 - tx)] + [abs(t[0] - tx) for t in rs])
                    if d < 1.0 * il and (hit is None or d < hit[0]):
                        hit = (d, ns, rs)
            if hit:
                for t in hit[1]:
                    t[2]["tup"] = (tx, ty)
                for t in hit[2]:
                    t[3].in_triplet, t[3].tup_actual, t[3].tup_normal = True, 3, 2
                continue
            if any(abs(r.src_bbox[0] + r.src_bbox[2] / 2.0 - tx) < 1.0 * il and r.in_triplet for r in rests) or (
                    any(r.in_triplet for r in rests) and any(c.get("tup") and abs(c["stem"][0] - tx) < 2.0 * il for c in ch)):
                continue                                     # 같은 묶음의 둘째 숫자
            if g["key"] == "text3":
                continue
            return False
        for c in best[1]:
            c["tup"] = (tx, ty)
    return True


def _mark_implicit(score, m, ch):
    """[v10.90] 같은 길이의 짧은 음 3·6·9·12개를 묶은 빔을 셋잇단(숫자 없음)으로 표시한다. 하나라도 표시했으면 True."""
    b, t = score.beats, score.beat_type
    for q in sorted(score.measures, key=lambda q: q.number):
        if q.number <= m.number and getattr(q, "time_sig_change", None):
            b, t = q.time_sig_change[:2]
    if t in (8, 16) and b % 3 == 0:
        return False
    by, n = {}, 0
    for c in ch:
        if c["beam"] is not None:
            by.setdefault(c["beam"], []).append(c)
    for g, cs in by.items():
        cs.sort(key=lambda c: c["stem"][0])
        if len(cs) in (3, 6, 9, 12) and not any(c.get("tup") or c["dotted"] for c in cs) and len({c["base"] for c in cs}) == 1 and cs[0]["base"] in (8, 16):
            for i, c in enumerate(cs):
                c["tup"] = (None, g, i // 3)
            n += 1
    return n > 0


def _joins(gray, x, y0, y1):
    """[v10.42] 세로칸 x에 [y0, y1) 획이 이어져 있나. 가파른 빔은 기둥까지 오면서 위아래로 비켜 가므로(너를위해 49마디) 같은 줄이 아니라
    겹치는 토막의 굵기를 본다 — 오선(가늘다)은 이어진 것으로 치지 않는다."""
    t = y1 - y0
    p = max(0, y0 - t)
    return any(p + b > y0 - 0.25 * t and p + a < y1 + 0.25 * t and b - a >= 0.6 * t for a, b in _runs(gray[p:y1 + t, x] < _DARK))


def _voices(ch, rests, cap, il, keep=False):
    """화음·쉼표를 성부로 나눈다: (믿음 3~1, [(화음 목록, 쉼표 목록)]) 또는 None. 박자가 꼭 맞는 것만.
    keep: [v10.42] 쉼표를 글꼴에서 읽었으면(찍혀 있는 것이 확실하면) 박자를 맞추려고 버리지 않는다(너를위해 49마디)."""
    L = lambda cs, rs: sum(_clen(c) for c in cs) + sum(r.quarter_length() for r in rs)
    xs = sorted((c["stem"][0] + (-0.6 if c["up"] else 0.6) * il, c["up"]) for c in ch)
    clash = any(b[0] - a[0] < (0.9 if a[1] != b[1] else 0.6) * il for a, b in zip(xs, xs[1:]))      # [v10.10] 방향이 같으면 촘촘해도 한 성부(아시나요)
    n = len(rests)
    subs = [[r for i, r in enumerate(rests) if k >> i & 1] for k in range(2 ** n)] if n <= 4 else [list(rests)]
    subs.sort(key=lambda s: -len(s))
    if not clash:
        for s in subs[:1] if keep else subs:
            if abs(L(ch, s) - cap) < 0.01:
                return 3, [(ch, s)]
    up, dn = [c for c in ch if c["up"]], [c for c in ch if not c["up"]]
    if up and dn:
        for a in subs:
            if abs(L(up, a) - cap) > 0.01:
                continue
            for b in subs:
                if not any(r in a for r in b) and abs(L(dn, b) - cap) < 0.01 and (not keep or len(a) + len(b) == n):
                    return 3, [(up, a), (dn, b)]
        # 한 성부는 마디를 채우고, 다른 성부는 가운데에서 들어온다(쉼표를 적지 않은 피아노 악보)
        for main, part in ((up, dn), (dn, up)):
            for a in subs:
                if len(a) != len(rests) or abs(L(main, a) - cap) > 0.01:
                    continue
                k = _fits(main, a, part, cap, il)
                if k:
                    return k, [(main, a), (part, [])] if main is up else [(part, []), (main, a)]
        # [v10.20] 쉼표가 짧은 성부의 것인 마디(감기 18마디: 1절은 쉬고 2절만 부르다 끝 박은 함께)
        for main, part in ((up, dn), (dn, up)):
            for a in subs:
                b = [r for r in rests if r not in a]
                if b and abs(L(main, a) - cap) < 0.01 and L(part, b) < cap + 0.01 and _fits(main, a, part, cap, il, b):
                    return 1, [(main, a), (part, b)] if main is up else [(part, b), (main, a)]
    return None


def _fits(main, rs, part, cap, il, prs=()):
    """part의 음마다 같은 자리에 선 main의 음과 시각이 맞고, 끝이 마디 끝이나 main의 어느 음 앞에 닿는가."""
    seq = sorted([(sum(h[0] for h in c["heads"]) / len(c["heads"]), _clen(c)) for c in main]
                 + [(r.src_bbox[0] + r.src_bbox[2] / 2.0, r.quarter_length()) for r in rs])
    on, t = [], 0.0
    for x, d in seq:
        on.append((x, t))
        t += d
    end = None
    for x, d_ in sorted([(sum(h[0] for h in c["heads"]) / len(c["heads"]), _clen(c)) for c in part]
                        + [(r.src_bbox[0] + r.src_bbox[2] / 2.0, r.quarter_length()) for r in prs]):
        near = [q for q in on if abs(q[0] - x) < 1.3 * il]
        if near:
            t0 = min(near, key=lambda q: abs(q[0] - x))[1]
            if end is not None and abs(t0 - end) > 0.01 and t0 < end:
                return 0
        elif end is not None:
            t0 = end
        else:
            return 0
        end = t0 + d_
    if abs(end - cap) < 0.01:
        return 2
    return 1 if end < cap and any(abs(end - q[1]) < 0.01 for q in on) else 0


def _glyph_rests(glyphs, gray, ys, x0, x1, old, sn):
    """[v10.10] PDF 음악 글꼴의 쉼표들 — 이미 있는 쉼표는 그대로 쓰고 빠진 것은 새로 만든다. 글자가 없는 쉼표는 뺀다."""
    from score.model import Element
    il = _il(ys)
    out, used = [], set()
    for g in sorted(glyphs, key=lambda q: q["x0"]):
        if not g["key"].startswith("rest") or g["size"] < 0.62:
            continue
        cx, cy = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0
        if not x0 <= cx <= x1 or not ys[0] - 3 * il <= cy <= ys[4] + 3 * il:
            continue
        base = int(g["key"][4:])
        if base == 1:                                      # 줄 아래에 매달리면 온쉼표, 줄 위에 앉으면 2분쉼표
            dt = min(abs(g["y0"] - y) for y in ys)
            db = min(abs(g["y1"] - y) for y in ys)
            base = 1 if dt <= db else 2
        near = [e for e in old if id(e) not in used and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 0.8 * il and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cy) < 1.2 * il]
        dot = _dot(gray, (cx, cy, 0, False, g["x1"] - g["x0"], il), il, True) if base > 1 else None
        if near and near[0].duration_base == base:
            e = near[0]
            used.add(id(e))
        else:
            e = Element(kind="rest", duration_base=base, dotted=bool(dot), staff_no=sn, src_x=int(g["x0"]),
                        src_bbox=(int(round(g["x0"])), int(round(g["y0"])), int(round(g["x1"] - g["x0"])), int(round(g["y1"] - g["y0"]))))
            if near:
                used.add(id(near[0]))
        out.append(e)
    return out


def rebuild(score, gray, staff_groups, m, sn):
    """m 마디의 sn 보표를 다시 읽어 바꾼다. 반환: 바꾸었는가(되돌리기는 부른 쪽이 snapshot으로)."""
    from score.model import Element, _alter_map
    from .ink_check import _DIA_TOP, _STEP
    grp = (staff_groups or {}).get(m.system) or []
    b = getattr(m, "_src_bounds", None)
    if sn - 1 >= len(grp) or not b:
        return False
    ys = grp[sn - 1]
    il = _il(ys)
    old = [e for e in m.elements if e.staff_no == sn]
    gl = getattr(score, "_glyphs", None) or None
    if (not gl and any(e.in_triplet and getattr(e, "tup_src", None) is not None for e in old)) or (not gl and any(e.kind == "note" and e.duration_base == 1 for e in old)):
        return False
    cues = [getattr(e, "cue", None) or 1.0 for e in old if e.kind == "note" and not e.is_grace]
    size = float(np.median(cues)) if cues else 1.0          # 음표 전체가 작게 찍힌 악보(오페라의 유령)
    if cues and max(cues) - min(cues) > 0.12 and sorted(cues)[len(cues) // 5] < size - 0.12:
        return False                                          # 큰 음과 작은 음이 섞인 마디
    first = min((q.number for q in score.measures if q.system == m.system), default=m.number) == m.number
    x0 = b[0] + (0.3 * il if not first else 0)
    if first:                                            # 줄 머리: 음자리표·조표·박자표 뒤부터
        hx = ((getattr(score, "header_x", None) or {}).get(m.system) or {}).get(sn) or {}
        lead = [v for k, v in hx.items() if k in ("clef", "key", "time") and v is not None]
        xs = [e.src_bbox[0] for e in old if e.src_bbox]
        x0 = max([b[0]] + [v + 1.3 * il for v in lead]) if lead else (min(xs) if xs else b[0] + 4 * il)
    if gl:                                               # [v10.30] 두 보표 사이의 덧줄 음은 이미 딴 보표의 음으로 읽힌 대로 둔다(내 여자라니까 9마디)
        ot = [(e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0) for e in m.elements if e.staff_no != sn and e.kind == "note" and e.src_bbox]
        gl = [g for g in gl if g["key"] not in ("head", "half", "whole") or ys[0] - il < (g["y0"] + g["y1"]) / 2.0 < ys[4] + il
              or not any(abs((g["x0"] + g["x1"]) / 2.0 - x_) < 0.4 * il and abs((g["y0"] + g["y1"]) / 2.0 - y_) < 0.3 * il for x_, y_ in ot)]
    got = read_staff(gray, ys, x0, b[1] - 0.3 * il, size,
                     ((grp[sn - 2][4] + ys[0]) / 2.0 if sn > 1 else -1e9, (ys[4] + grp[sn][0]) / 2.0 if sn < len(grp) else 1e9), glyphs=gl)
    if not gl:                                           # 그림뿐인 악보: 스치는 기둥을 가린 것과 가리지 않은 것을 모두 후보로
        old_way = read_staff(gray, ys, x0, b[1] - 0.3 * il, size,
                             ((grp[sn - 2][4] + ys[0]) / 2.0 if sn > 1 else -1e9, (ys[4] + grp[sn][0]) / 2.0 if sn < len(grp) else 1e9), own=False)
        if old_way:
            got = (old_way[0] + (got[0] if got else []), old_way[1])
    if not got or not got[0]:
        return False
    from score.editing import _capacity_of
    cap = _capacity_of(score, m)
    rests = sorted((e for e in old if e.kind == "rest" and e.src_bbox), key=lambda e: e.src_bbox[0])
    if not gl:                                           # 그림뿐인 악보: 빠진 쉼표를 모양으로
        busy = [h[0] for c in got[0][0] for h in c["heads"]] + [c["stem"][0] for c in got[0][0]]
        more = [{"key": k, "x0": a, "y0": b_, "x1": c_, "y1": d_, "size": 1.0} for k, a, b_, c_, d_ in ink_rests(gray, ys, x0, b[1] - 0.3 * il, busy)]
        more = [g for g in more if not any(abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - (g["x0"] + g["x1"]) / 2.0) < 1.0 * il for e in rests)]
        if more:
            rests = sorted(rests + _glyph_rests(more, gray, ys, x0, b[1] - 0.3 * il, [], sn), key=lambda e: e.src_bbox[0])
    if gl:
        rests = _glyph_rests(gl, gray, ys, x0, b[1] - 0.3 * il, rests, sn)
    best = None
    lim = ((grp[sn - 2][4] + ys[0]) / 2.0 if sn > 1 else ys[0] - 8 * il, (ys[4] + grp[sn][0]) / 2.0 if sn < len(grp) else ys[4] + 8 * il)
    # [v10.42] 글꼴로 읽은 쉼표는 찍혀 있는 것이 확실하다: 쉼표를 모두 쓰는 풀이를 먼저 찾고, 없을 때만(여러 마디가 한 마디로 붙은 곳 등) 일부를 뺀다
    for keep in ((True, False) if gl else (False,)):
        for ch in got[0]:
            for r in rests if gl else ():
                r.in_triplet = False
            for c in ch if gl else ():
                c.pop("tup", None)
            if gl and not _mark_triplets(ch, gl, ys, il, lim, rests):
                continue
            rt = [r for r in rests if r.in_triplet]
            v = _voices(ch, rests, cap, il, keep)
            # [v10.50] 믿음이 같으면 원본의 기둥을 더 많이 설명하는 풀이(두 성부가 함께 쓰는 머리 — 정말 사랑했을까 6·7마디)
            k = (v[0], len(ch)) if v else None                # [v10.60] 그림뿐인 악보에도(거리에서 8마디)
            if v and (best is None or k > best_k):
                best, best_rt, best_k = v, rt, k
        if best is not None:
            for r in rests if gl else ():                    # 고른 풀이의 셋잇단 쉼표만
                r.in_triplet = any(r is q for q in best_rt)
            break
    if best is None:                                     # [v10.90] 숫자 없이 이어지는 셋잇단(Erstarrung): 셋씩 묶인 빔을 셋잇단으로 보면 꼭 맞는가
        for ch in got[0]:
            if _mark_implicit(score, m, ch):
                v = _voices(ch, rests, cap, il)
                if v and (best is None or (v[0], len(ch)) > best_k):
                    best, best_k = v, (v[0], len(ch))
                else:
                    for c in ch:
                        if c.get("tup") and c["tup"][0] is None:
                            c.pop("tup")
    if best is None and m.target_capacity is not None:   # [v10.10] 음이 빠진 채 셈한 마디 길이를 이 마디의 박자로 삼은 것 — 악보의 박자로도 본다
        ts = (score.beats, score.beat_type)
        for q in sorted(score.measures, key=lambda q: q.number):
            if q.number <= m.number and getattr(q, "time_sig_change", None):
                ts = q.time_sig_change
        nom = ts[0] * 4.0 / ts[1]
        if abs(nom - cap) > 0.01:
            for ch in got[0]:
                v = _voices(ch, rests, nom, il)
                if v and (best is None or v[0] > best[0]):
                    best = v
            if best is not None:
                m.target_capacity = None
    if best is None and min(q.number for q in score.measures) == m.number and getattr(score, "_omr_sheet", 1) in (1, None):
        # [v10.30] 못갖춘마디로 시작하는 곡의 첫 마디(겁쟁이): 다른 보표가 비었거나 같은 길이일 때 찍힌 만큼만으로 본다
        others = {}
        for e in m.elements:
            if e.staff_no != sn:
                others[(e.staff_no, e.voice_no)] = others.get((e.staff_no, e.voice_no), 0.0) + e.quarter_length()
        for ch in got[0]:
            if len({c["up"] for c in ch}) == 1:
                tot = sum(_clen(c) for c in ch) + sum(r.quarter_length() for r in rests)
                if 0.4 < tot < cap - 0.01 and others and all(abs(v - tot) < 0.01 for v in others.values()):
                    v = _voices(ch, rests, tot, il)
                    if v and (best is None or v[0] > best[0]):
                        best = v
    if best is None:
        return False
    best = best[1]
    notes = [e for e in old if e.kind == "note" and e.src_bbox]
    cl = ((getattr(score, "staff_clefs", None) or {}).get(m.system) or [])
    clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
    cc = sorted((float(getattr(e, "clef_x", None) or (e.src_x or 0) - 2.0 * il), e.clef_change) for e in old if e.clef_change)
    if cc and not gl:
        return False
    for q in sorted((q for q in score.measures if q.system == m.system and q.number < m.number), key=lambda q: q.number):
        for e in sorted((e for e in q.elements if e.staff_no == sn and e.clef_change), key=lambda e: e.src_x or 0):
            clef = e.clef_change                         # 이 줄 앞 마디에서 이미 바뀐 음자리표
    clef0 = clef

    def clef_at(x):
        c = clef0
        for cx_, k_ in cc:
            if x > cx_:
                c = k_
        return c
    ks = _alter_map(score.key_at(m.number))
    cg = max([e.chord_group for q in score.measures for e in q.elements if e.chord_group is not None] + [0]) + 1
    bg = max([e.beam_group for q in score.measures for e in q.elements if e.beam_group is not None] + [0]) + 1
    vbase = min((e.voice_no for e in old), default=1)
    used, new, fresh, bmap = set(), [], [], {}
    for e in old:
        e.gap_voice = False
    for vi, (chs, rs) in enumerate(best):
        for r in rs:
            r.voice_no = vbase + vi
            new.append(r)
        for c in chs:
            gid = -1
            if len(c["heads"]) > 1:
                gid, cg = cg, cg + 1
            if c["beam"] is not None and c["beam"] not in bmap:
                bmap[c["beam"]], bg = bg, bg + 1
            for (hx_, hy, p, hol, w, h) in c["heads"]:
                clef = clef_at(hx_)
                near = [e for e in notes if id(e) not in used and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - hx_) < 0.5 * il
                        and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - hy) < 0.3 * il]
                e = min(near, key=lambda q: (q.is_grace, abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - hx_))) if near else None
                if e is None:
                    dia = _DIA_TOP.get(clef, 38) - p
                    e = Element(kind="note", duration_base=4, dotted=False, step=_STEP[dia % 7], octave=dia // 7, alter=ks.get(_STEP[dia % 7], 0),
                                src_bbox=(int(round(hx_ - w / 2.0)), int(round(hy - h / 2.0)), int(w), int(h)), src_x=int(hx_ - w / 2.0), staff_no=sn)
                    if size < 0.95:
                        e.cue = size
                    fresh.append(e)
                used.add(id(e))
                dia = _DIA_TOP.get(clef, 38) - p
                if near and (e.step, e.octave) != (_STEP[dia % 7], dia // 7):      # 자리는 맞는데 음이름이 다르면 자리를 따른다
                    e.step, e.octave, e.alter = _STEP[dia % 7], dia // 7, {"sharp": 1, "flat": -1, "natural": 0}.get(e.accidental, ks.get(_STEP[dia % 7], 0))
                e.synthetic = e.auto_added = False           # 자리·기둥·빔을 모두 원본에서 다시 쟀다
                same = e.duration_base == c["base"] and e.src_stem is not None and (e.beam_group not in (-1, None)) == (c["beam"] is not None)
                e.duration_base, e.dotted, e.is_grace, e.voice_no, e.chord_group = c["base"], c["dotted"], False, vbase + vi, gid
                e.in_triplet = False
                e.double_dot, e.dot_gap = bool(c.get("gap2")), c.get("gap2")
                if c.get("tup"):
                    e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
                    mates = [q for q in chs if q.get("tup") == c["tup"]]
                    if c is mates[0]:
                        hx3 = [sum(h[0] for h in q["heads"]) / len(q["heads"]) for q in mates]
                        e.tup_hide = c["tup"][0] is None
                        e.tup_src = None if e.tup_hide else (float(c["tup"][0] - sum(hx3) / len(hx3)), float(c["tup"][1] - hy))
                    else:
                        e.tup_src = None
                e.beam_group = bmap[c["beam"]] if c["beam"] is not None else -1
                e.stem_dir_img = "up" if c["up"] else "down"
                if not same:
                    e.src_beams = None
                e.src_stem = c["stem"] if c["base"] != 1 else None
                dt = _dot(gray, (hx_, hy, p, hol, w, h), il, c["up"]) if c["dotted"] else None
                if dt:
                    e.dot_dx, e.dot_dy = dt[0] - (e.src_bbox[0] + e.src_bbox[2] / 2.0), dt[1] - (e.src_bbox[1] + e.src_bbox[3] / 2.0)
                new.append(e)
    for g_ in sorted({c["beam"] for _c, _r in best for c in _c if c["beam"] is not None}):
        mem = sorted((c for _c, _r in best for c in _c if c["beam"] == g_), key=lambda c: c["stem"][0])
        bs = measure_beams(gray, [(c["stem"], (min if c["up"] else max)(h[1] for h in c["heads"]), c["up"]) for c in mem], il)
        for i, c in enumerate(mem):
            for e in new:
                if e.kind == "note" and e.beam_group == bmap[g_] and e.src_stem == c["stem"]:
                    e.src_beams = bs[i] if bs else None
    for e in new:                                          # 원본에 잉크가 없는 임시표는 잘못 붙은 것이다
        if e.kind == "note" and e.accidental and e.src_bbox:
            ax = e.src_bbox[0] + e.src_bbox[2] / 2.0 + (e.acc_dx if e.acc_dx is not None else -1.35 * il)
            ay = e.src_bbox[1] + e.src_bbox[3] / 2.0
            r_ = gray[int(max(0, ay - 1.3 * il)):int(ay + 1.0 * il), int(max(0, ax - 0.45 * il)):int(ax + 0.45 * il)] < _DARK
            if not r_.size or r_.any(axis=1).mean() < 0.6:
                e.accidental, e.alter = None, ks.get(e.step, 0)
    for vi, (chs, rs) in enumerate(best):
        if len(best) > 1 and sum(_clen(c) for c in chs) + sum(r.quarter_length() for r in rs) < cap - 0.01:
            for e in new:
                if e.voice_no == vbase + vi:
                    e.gap_voice = True
    gone = [e for e in notes if id(e) not in used and not e.is_grace]
    keep_g = [e for e in old if e.is_grace and id(e) not in used]
    real = [e for e in new if e.kind == "note"]
    cx = lambda e: e.src_bbox[0] + e.src_bbox[2] / 2.0
    for g in gone:                                       # 버린 음에 달린 것은 가장 가까운 음으로
        t = min(real, key=lambda e: abs(cx(e) - cx(g)) + abs(e.src_bbox[1] - g.src_bbox[1]) * 0.3)
        if abs(cx(t) - cx(g)) < 1.5 * il:
            t.lyrics = t.lyrics or g.lyrics
            t.dynamic = t.dynamic or g.dynamic
        for a in score.arcs:
            if a.start is g:
                a.start = t
            if a.stop is g:
                a.stop = t
    score.arcs[:] = [a for a in score.arcs if a.start is not a.stop]
    for e in new:
        e.clef_change = None
    for cx_, k_ in cc:
        r_ = [e for e in new if e.src_bbox and cx(e) > cx_]
        if not r_:
            return False
        t = min(r_, key=cx)
        t.clef_change, t.clef_x = k_, cx_
    if gl:                                               # X 머리
        xh = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in gl if g["key"] == "xhead"]
        for e in real:
            if any(abs(cx(e) - x_) < 0.4 * il and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - y_) < 0.4 * il for x_, y_ in xh):
                e.head = "x"
            elif e.head == "x" and xh:
                e.head = ""
    m.elements[:] = [e for e in m.elements if e.staff_no != sn] + new + keep_g
    m.elements.sort(key=lambda e: (e.src_x or 0))
    for e in new:
        e._orig = (e.step, e.octave, e.duration_base, e.src_x)      # 원본에서 잰 기둥·빔으로 그린다
    uh = dict(getattr(m, "unexplained_heads", None) or {})
    uh.pop(sn, None)
    m.unexplained_heads = uh
    lo, hi = ys[0] - 3.5 * il, ys[4] + 3.5 * il
    score.ink_blobs = [q for q in getattr(score, "ink_blobs", None) or [] if not (
        q.get("kind") == "head" and b[0] - il < (q["box"][0] + q["box"][2]) / 2.0 < b[1] + il and lo < (q["box"][1] + q["box"][3]) / 2.0 < hi)]
    score.suggestions = [q for q in getattr(score, "suggestions", None) or [] if not (q.get("measure") == m.number and q.get("staff_no", q.get("staff", sn)) == sn)]
    if fresh and gl:                                     # [v10.30] 새로 넣은 음의 임시표도 글꼴에서(넌 감동이었어 23마디)
        from .glyph_sync import sync_accidentals
        sync_accidentals(score, gl, staff_groups, only=m)
    elif fresh:
        from types import SimpleNamespace
        from .ink_check import recover_accidentals
        try:
            recover_accidentals(SimpleNamespace(measures=[m]), gray, staff_groups)
        except Exception:
            pass
    return True


def snapshot(score, m):
    return (list(m.elements), [(e, dict(vars(e))) for e in m.elements], list(score.arcs), [(a, a.start, a.stop) for a in score.arcs],
            getattr(m, "unexplained_heads", None), list(getattr(score, "ink_blobs", None) or []), list(getattr(score, "suggestions", None) or []), m.target_capacity)


def restore(score, m, s):
    m.elements[:] = s[0]
    for e, d in s[1]:
        vars(e).clear()
        vars(e).update(d)
    score.arcs[:] = s[2]
    for a, p, q in s[3]:
        a.start, a.stop = p, q
    m.unexplained_heads, score.ink_blobs, score.suggestions, m.target_capacity = s[4], s[5], s[6], s[7]


def drop_stem_bars(gray, ctx):
    """[v10.05] 한 보표 악보에서 큰 화음의 기둥이 오선을 끝까지 지나 마디선으로 읽힌 것(오페라의 유령 5번째 줄: 한 마디가 둘로 갈라짐)을 마디를 만들기 전에 지운다.
    그 세로줄이 화음(머리 둘 이상)의 기둥이고, 오선 밖까지 나가 있을 때만. 반환: 지운 자리들."""
    from .free_meter import drop_virtual_bars
    cuts = {}
    for sid, grp in (ctx.get("staff_groups") or {}).items():
        if len(grp) != 1:
            continue
        ys = grp[0]
        il = _il(ys)

        def cov(x):
            a = gray[int(ys[0]):int(ys[4]) + 1, max(0, int(x) - 2):int(x) + 3] < 190
            return float(a.mean(axis=0).max()) if a.size else 1.0
        cs = [cov(x) for x in (ctx.get("barlines") or {}).get(sid) or [] if isinstance(x, (int, float))]
        solid = len(cs) >= 3 and sorted(cs)[len(cs) // 2] >= 0.98
        for x in list((ctx.get("barlines") or {}).get(sid) or []):
            if not isinstance(x, (int, float)):
                continue
            if solid and 0.5 < cov(x) < 0.9:                       # 위아래로 늘어선 임시표를 마디선으로 읽은 것(같은 줄의 다른 마디선은 모두 꽉 찬 세로줄이다)
                cuts.setdefault(sid, []).append(x)
                continue
            n = {True: [], False: []}
            for size in (0.8, 0.9, 1.0):
                for h in find_heads(gray, ys, x - 1.6 * il, x + 1.6 * il, size):
                    for up in (True, False):
                        st = _stem_of(gray, h, il, up)
                        if st and abs(st[0] - x) < 0.25 * il and (st[1] < ys[0] - 0.5 * il or st[2] > ys[4] + 0.5 * il):
                            if not any(abs(h[1] - q[1]) < 0.4 * il for q in n[up]):
                                n[up].append(h)
            if max(len(n[True]), len(n[False])) >= 2:
                cuts.setdefault(sid, []).append(x)
    if cuts:
        drop_virtual_bars(ctx, cuts)
    return cuts


def _stroke_list(gray, st, hy, up, il, side):
    """기둥 옆 0.35칸 자리의 빔 줄들 [(가운데 y, 두께, x)] — 바깥 빔부터."""
    x, y0, y1 = st
    H, W = gray.shape[:2]
    a, b = (int(y0 - 0.5 * il), int(min(hy - 0.65 * il, y0 + 2.7 * il))) if up else (int(max(hy + 0.65 * il, y1 - 2.7 * il)), int(y1 + 0.5 * il))
    a, b, xx = max(0, a), min(H, b), int(round(x + side * 0.35 * il))
    if not 0 <= xx < W or b <= a:
        return []
    r = [(a + (p + q - 1) / 2.0, float(q - p), float(xx)) for p, q in _runs(gray[a:b, xx] < _DARK) if 0.28 * il <= q - p <= 0.85 * il]
    # [v10.40] 촘촘한 16분에서 옆 음의 짧은 빔 토막이 여기까지 뻗어 있을 수 있다(사랑two 49마디) — 이 기둥에 바로 붙은 것만
    x3 = [int(round(x + side * f * il)) for f in (0.1, 0.16, 0.22)]
    r = [q for q in r if all(0 <= v < W and _joins(gray, v, int(q[0] - 0.5 * q[1]), int(q[0] + 0.5 * q[1]) + 1) for v in x3)]
    return r if up else r[::-1]


def measure_beams(gray, group, il):
    """group: [(기둥, 기둥 쪽 끝 머리 y, 위?)] 왼쪽부터. 음마다 src_beams 목록 [(x1, y1, x2, y2, 두께)…] 또는 None."""
    n = len(group)
    L = [_stroke_list(gray, st, hy, up, il, -1) for st, hy, up in group]
    R = [_stroke_list(gray, st, hy, up, il, 1) for st, hy, up in group]
    if not R[0] or not L[-1]:
        return None
    x0, x1 = group[0][0][0], group[-1][0][0]
    (ya, ta, xa), (yb, tb, xb) = R[0][0], L[-1][0]
    if xb - xa < 0.5 * il:
        return None
    k = (yb - ya) / (xb - xa)
    if abs(k) > 0.8:
        return None
    at = lambda x: ya + k * (x - xa)
    th = (ta + tb) / 2.0
    main = (x0, at(x0), x1, at(x1), th)
    out = [[main] for _ in group]
    lev = max([len(q) for q in L[1:]] + [len(q) for q in R[:-1]])
    for v in range(1, lev):
        tied = [len(R[i]) > v and len(L[i + 1]) > v for i in range(n - 1)]
        for i in range(n - 1):
            if tied[i]:
                d = (R[i][v][0] - at(R[i][v][2]) + L[i + 1][v][0] - at(L[i + 1][v][2])) / 2.0
                b = (group[i][0][0], at(group[i][0][0]) + d, group[i + 1][0][0], at(group[i + 1][0][0]) + d, th)
                out[i].append(b)
                out[i + 1].append(b)
        for i in range(n):
            if (i and tied[i - 1]) or (i < n - 1 and tied[i]):
                continue
            for q, s in ((L[i] if i else [], -1), (R[i] if i < n - 1 else [], 1)):
                if len(q) > v:                                # 반쪽 빔: 잉크가 끊기는 데까지
                    y, x = q[v][0], q[v][2]
                    kx = 0
                    hh = max(1, int(0.32 * q[v][1]))              # [v10.40] 오선에 겹친 반쪽 빔: 가운데만 보면 오선을 따라 더 길게 잰다(안되나요)
                    while kx < 2.5 * il:
                        yy, xx = int(round(y + k * s * kx)), int(x + s * kx)
                        if not 0 <= xx < gray.shape[1] or (gray[max(0, yy - hh):yy + hh + 1, xx] < _DARK).mean() < 0.7:
                            break
                        kx += 1
                    xe, d = x + s * kx, y - at(x)
                    xs_, ys_ = sorted((group[i][0][0], xe)), None
                    out[i].append((xs_[0], at(xs_[0]) + d, xs_[1], at(xs_[1]) + d, th))
                    break
    return out


def bracket_tips(score, gray, staff_groups, staff_left):
    """[v10.05] 줄 머리 대괄호 끝 꺾쇠를 원본 윤곽대로 그린다(남촌: 글꼴보다 납작하다) → 그 줄 첫 마디의 bracket_tip = {위?: [(x, y) 칸…]}.
    x는 오선 왼쪽 끝, y는 그 보표 맨 윗줄(아랫줄)에서 잰다. 두 끝을 모두 찾았을 때만."""
    n = 0
    H, W = gray.shape[:2]
    for ln, grp in (staff_groups or {}).items():
        ms = [m for m in score.measures if m.system == ln]
        xl = (staff_left or {}).get(ln)
        if not ms or xl is None:
            continue
        m = min(ms, key=lambda q: q.number)
        sp = getattr(m, "bracket_span", None) or ((1, len(grp)) if ln in (getattr(score, "bracket_systems", None) or ()) else None)
        if not sp:
            continue
        il = _il(grp[0])
        tip = {}
        for up in (True, False):
            y = grp[sp[0] - 1][0] if up else grp[sp[1] - 1][4]
            x0, x1 = int(max(0, xl - 1.8 * il)), int(min(W, xl + 1.6 * il))
            y0, y1 = (int(max(0, y - 2.4 * il)), int(y - 0.12 * il)) if up else (int(y + 0.18 * il), int(min(H, y + 2.4 * il)))
            if y1 - y0 < il:
                continue
            k, lab, st, _c = cv2.connectedComponentsWithStats((gray[y0:y1, x0:x1] < 150).astype(np.uint8), connectivity=8)
            c = [j for j in range(1, k) if x0 + st[j][0] < xl - 0.2 * il and 0.8 * il < st[j][2] < 2.8 * il and st[j][3] < 2 * il
                 and (st[j][1] > 0 and st[j][1] + st[j][3] >= y1 - y0 - 2 if up else st[j][1] <= 1 and st[j][1] + st[j][3] < y1 - y0)]
            if len(c) != 1:
                continue
            big = cv2.resize((lab == c[0]).astype(np.uint8) * 255, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
            cs, _h = cv2.findContours((big > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            q = max(cs, key=len)[:, 0, :]
            tip[up] = [((x0 + (px + 0.5) / 4.0 - xl) / il, (y0 + (py + 0.5) / 4.0 - y) / il) for px, py in q[::2]]
        if len(tip) == 1:                                    # 한쪽 끝이 줄 머리 세로선과 붙어 있으면 다른 끝을 뒤집어 쓴다
            u = next(iter(tip))
            tip[not u] = [(px, -py) for px, py in tip[u]]
        if len(tip) == 2:
            m.bracket_tip = tip
            n += 1
    return n


_LETTERS = {}


def _soft(im):
    """같은 크기로 줄이고 번지게 — 글꼴마다 다른 획 굵기를 덜 탄다."""
    return cv2.GaussianBlur(cv2.resize(im, (32, 40), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 2.0).astype(float)


def letter_scores(ink):
    """홀로 선 큰 글자 A~H와의 닮음 [(점수, 글자)…] 큰 순서."""
    if not _LETTERS:
        from PIL import Image, ImageDraw, ImageFont
        from score import render as sr
        for path in (sr._FONT_PATH, sr._FONT_KO_PATH):
            try:
                f = ImageFont.truetype(path, 120)
            except OSError:
                continue
            for c in "ABCDEFGH":
                bb = f.getbbox(c)
                im = Image.new("L", (bb[2] - bb[0], bb[3] - bb[1]), 0)
                ImageDraw.Draw(im).text((-bb[0], -bb[1]), c, fill=255, font=f)
                a = np.asarray(im)
                yy, xx = np.nonzero(a > 127)
                a = a[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
                _LETTERS.setdefault(c, []).append((_soft(a), a.shape[1] / float(a.shape[0])))
    h, w = ink.shape
    g = _soft(ink.astype(np.uint8) * 255).ravel()
    if g.std() < 1:
        return []
    out = []
    for c, L in _LETTERS.items():
        v = [float(np.corrcoef(g, t.ravel())[0, 1]) for t, ar in L if 0.7 < (w / float(h)) / ar < 1.4]
        if v:
            out.append((max(v), c))
    return sorted(out, reverse=True)


def snap_ai_chords(items, gray, il):
    """[v10.05] AI가 읽은 코드 이름의 자리를 원본에서 확인한다. 그 자리(또는 바로 옆)에 근음 글자가 실제로 찍혀 있으면 그 자리로 맞추고 measured를 적는다.
    제자리에는 없고, 옆의 같은 글자는 이미 다른 코드가 쓰고 있으면 한 번 더 넣은 것이므로 버린다(그리운 금강산 18마디: F7이 셈여림 mp 자리에도 들어감)."""
    H, W = gray.shape[:2]
    out, used = [], []

    def root_at(it, wide):
        c = (it["text"] or "").strip()[:1]
        x0, x1 = int(max(0, it["x0"] - wide * il)), int(min(W, it["x0"] + (wide + 1.2) * il))
        h0 = float(it.get("h") or 1.6 * il)
        dy = 0.35 * il if wide < 1 else 2.6 * il
        y0, y1 = int(max(0, it["y"] - h0 / 2.0 - dy - 2)), int(min(H, it["y"] + h0 / 2.0 + dy + 2))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        k, lab, st, _c = cv2.connectedComponentsWithStats((gray[y0:y1, x0:x1] < _DARK).astype(np.uint8), connectivity=8)
        best = None
        for j in range(1, k):
            x, y, w, h, _a = st[j]
            if not (0.8 * il <= h <= 2.6 * il and 0.4 * il <= w <= 2.4 * il):
                continue
            sc = letter_scores(lab[y:y + h, x:x + w] == j)
            if sc and sc[0][1] == c and sc[0][0] >= 0.72:
                q = (float(x0 + x), float(y0 + y + h / 2.0), float(h), sc[0][0])
                if best is None or abs(q[0] - it["x0"]) + abs(q[1] - it["y"]) < abs(best[0] - it["x0"]) + abs(best[1] - it["y"]):
                    best = q
        return best
    todo = []
    for it in items:
        t = (it.get("text") or "").strip()
        if it.get("src") != "ai" or it.get("x0") is None or not t[:1] or t[0] not in "ABCDEFG":
            out.append(it)
            continue
        q = root_at(it, 0.6)
        if q:
            it = dict(it, measured=True)
            used.append(q)
            out.append(it)
        else:
            out.append(it)
            todo.append(it)
    for it in todo:
        q = root_at(it, 3.5)
        i = next(k for k, v in enumerate(out) if v is it)
        if not q:
            continue
        if any(abs(q[0] - u[0]) < 0.5 * il and abs(q[1] - u[1]) < 0.8 * il for u in used):
            out.pop(i)
            continue
        dx = q[0] - it["x0"]
        out[i] = dict(it, x0=q[0], x1=it["x1"] + dx, y=q[1], measured=True)
        used.append(q)
    return out


def rehearsal_letters(gray, score, staff_groups, staff_left, have, il0):
    """[v10.05] 연습 번호 글자(줄 머리나 마디선 위에 홀로 찍힌 큰 A·B·C…, 남촌 'B')를 모양으로 찾는다. 반환: 글자 항목들."""
    out = []
    H, W = gray.shape[:2]
    for ln, grp in (staff_groups or {}).items():
        ys = grp[0]
        il = _il(ys)
        bars = [m._src_bounds[0] for m in score.measures if m.system == ln and getattr(m, "_src_bounds", None)]
        if (staff_left or {}).get(ln) is not None:
            bars.append(staff_left[ln])
        y0, y1 = int(max(0, ys[0] - 8 * il)), int(max(0, ys[0] - 0.8 * il))
        for bx in sorted(set(bars)):
            x0, x1 = int(max(0, bx - 2.5 * il)), int(min(W, bx + 3.5 * il))
            if y1 - y0 < 2 * il:
                continue
            reg = (gray[y0:y1, x0:x1] < _DARK).astype(np.uint8)
            k, lab, st, _c = cv2.connectedComponentsWithStats(reg, connectivity=8)
            for j in range(1, k):
                x, y, w, h, _a = st[j]
                if not (1.5 * il <= h <= 3.2 * il and 0.8 * il <= w <= 2.8 * il) or x == 0 or y == 0 or x + w >= x1 - x0 or y + h >= y1 - y0:
                    continue
                X, Y = x0 + x, y0 + y
                pad = int(1.3 * il)                          # 홀로 서 있어야 한다(코드 이름·낱말이 아니다)
                around = (gray[max(0, Y - int(0.4 * il)):Y + h + int(0.4 * il), max(0, X - pad):X + w + pad] < _DARK).sum() - (lab[y:y + h, x:x + w] == j).sum()
                if around > 0.05 * il * il or any(i.get("x0") is not None and i["x0"] < X + w + il and i["x1"] > X - il and abs(i.get("y", -9e9) - (Y + h / 2.0)) < 1.5 * il for i in have + out):
                    continue
                sc = letter_scores(lab[y:y + h, x:x + w] == j)
                if sc and sc[0][0] >= 0.82 and (len(sc) < 2 or sc[0][0] - sc[1][0] > 0.08):
                    out.append({"kind": "text", "text": sc[0][1], "x0": float(X), "x1": float(X + w), "y": float(Y + h / 2.0), "h": float(h), "cap": True})
    return out


def drop_false_keys(score, staff_groups, glyphs=None):
    """[v10.05] 화음 앞의 임시표들을 새 조표로 읽은 것(오페라의 유령 24마디: ♭ 둘) → 마디선과 첫 음 사이에 조표가 들어갈 자리가 없으면 지운다."""
    from score.model import _alter_map
    out = []
    ms = sorted(score.measures, key=lambda q: q.number)
    for i, m in enumerate(ms):
        if m.key_change is None or i == 0 or ms[i - 1].system != m.system or not getattr(m, "_src_bounds", None):
            continue
        grp = (staff_groups or {}).get(m.system)
        xs = [e.src_bbox[0] for e in m.elements if e.src_bbox and not e.is_grace]
        if not grp or not xs:
            continue
        il = _il(grp[0])
        # [v10.30] 글꼴로 임시표를 읽는 쪽: 조표는 모든 보표에 찍힌다 — 마디 머리에 임시표가 하나도 없는 보표가 있으면 화음의 임시표를 잘못 읽은 것(넌 감동이었어 23마디)
        acc = [g for g in glyphs or [] if g["key"] in ("sharp", "flat", "natural")]
        none = len(acc) >= 3 and any(not any(m._src_bounds[0] - 0.5 * il < g["x0"] < m._src_bounds[0] + 4.0 * il and ys[0] - 1.6 * il < (g["y0"] + g["y1"]) / 2.0 < ys[4] + 1.6 * il
                                             for g in acc) for ys in grp)
        if m.key_change == 0 and not none:
            continue
        if not none and min(xs) - m._src_bounds[0] >= (0.75 * abs(m.key_change) + 0.6) * il:
            continue
        old = score.key_at(ms[i - 1].number)
        m.key_change = None
        span = [m]
        for q in ms[i + 1:]:
            if q.key_change is not None:
                if q.key_change == old:
                    q.key_change = None
                break
            span.append(q)
        ks = _alter_map(old)
        for q in span:                                       # 조표를 따르던 음의 높이를 되돌린다(마디 안 임시표는 이어서 적용)
            seen = {}
            for e in sorted((e for e in q.elements if e.kind == "note"), key=lambda e: e.src_x or 0):
                k = (e.staff_no, e.step, e.octave)
                if e.accidental:
                    seen[k] = {"sharp": 1, "flat": -1, "natural": 0}.get(e.accidental, e.alter)
                else:
                    e.alter = seen.get(k, ks.get(e.step, 0))
        out.append(m.number)
    return out


def touched_accidentals(score, gray, staff_groups, only=None):
    """[v10.06] 앞 음의 꼬리 끝 등이 닿아 한 덩어리가 된 올림표·제자리표(남촌 15마디)를 찾는다. 덩어리로 자르지 않고 글꼴 모양을 그 자리에 대어,
    획은 거의 다 차 있고 획 사이는 비어 있는지 본다. 반환: 마디 번호들."""
    ink = (gray < _DARK).astype(np.float32)
    H, W = gray.shape[:2]
    ALT = {"sharp": ("\uE262", 1), "natural": ("\uE261", 0)}
    tpls = {}
    out = []

    def tpl(key, sp):
        k = (key, round(sp, 1))
        if k not in tpls:
            g = _glyph(ALT[key][0], sp)
            if g is None:
                return None
            core = cv2.erode(g.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
            wide = cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            rows = np.nonzero(g.any(1))[0]
            hole = np.zeros_like(g)
            for r in rows:                                 # 두 세로획 사이의 빈 곳
                c = np.nonzero(g[r])[0]
                hole[r, c.min():c.max() + 1] = True
            tpls[k] = (core, hole & ~wide)
        return tpls[k]
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        ns = [e for e in m.elements if e.kind == "note" and e.src_bbox and not e.is_grace and not e.accidental]
        for e in ns:
            if (only and e not in only) or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys) * (getattr(e, "cue", None) or 1.0)
            x0, cy = e.src_bbox[0], e.src_bbox[1] + e.src_bbox[3] / 2.0
            if any(o is not e and o.src_bbox and o.src_bbox[0] < x0 - 0.15 * il and o.src_bbox[0] + o.src_bbox[2] > x0 - 0.9 * il
                   and abs(o.src_bbox[1] + o.src_bbox[3] / 2.0 - cy) < 1.6 * il for o in m.elements):
                continue
            best = []
            for key in ALT:
                b = None
                for f in (0.92, 1.0, 1.06):
                    t = tpl(key, il * f)
                    if t is None:
                        continue
                    core, hole = t
                    h, w = core.shape
                    for dy in (-1, 0, 1):
                        top = int(round(cy - h / 2.0)) + dy
                        xa, xb = int(max(0, x0 - 0.75 * il - w)), int(min(W, x0 - 0.02 * il))
                        if top < 0 or top + h > H or xb - xa < w:
                            continue
                        s = ink[top:top + h, xa:xb]
                        hm = hole.copy()
                        for y in ys:
                            r = int(round(y)) - top
                            if -3 < r < h + 3:
                                hm[max(0, r - 2):max(0, r + 3)] = False
                        if hm.sum() < 5:
                            continue
                        c = cv2.matchTemplate(s, core.astype(np.float32), cv2.TM_CCORR)[0] / core.sum()
                        q = 1 - cv2.matchTemplate(s, hm.astype(np.float32), cv2.TM_CCORR)[0] / hm.sum()
                        i = int(np.argmax(np.minimum(c, q)))
                        v = float(min(c[i], q[i]))
                        if b is None or v > b[0]:
                            b = (v, key, xa + i + w / 2.0)
                if b:
                    best.append(b)
            sc = {b[1]: b for b in best}
            # 올림표 잉크는 제자리표 모양도 채운다(획이 겹침) → 올림표가 차 있으면 올림표다. 25곡에서 있는 것은 0.85 이상, 없는 자리는 0.62 이하
            if sc.get("sharp", (0,))[0] >= 0.88:
                best = [sc["sharp"]]
            elif sc.get("natural", (0,))[0] >= 0.88 and sc.get("sharp", (0,))[0] < 0.8:
                best = [sc["natural"]]
            else:
                continue
            _v, key, cx = best[0]
            old = e.alter
            e.accidental, e.alter, e.acc_dx = key, ALT[key][1], float(cx - (x0 + e.src_bbox[2] / 2.0))
            for o in m.elements:
                if o.kind == "note" and o is not e and (o.src_x or 0) > (e.src_x or 0) and (o.staff_no, o.step, o.octave) == (e.staff_no, e.step, e.octave) \
                        and not o.accidental and o.alter == old:
                    o.alter = e.alter
            out.append(m.number)
    return sorted(set(out))
