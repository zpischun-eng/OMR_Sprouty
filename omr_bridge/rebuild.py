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
        if L < 1.9 * il or L > 9 * il:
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
            cn.append(sum(1 for r in _runs(gray[a:b, xx] < _DARK) if 0.28 * il <= r[1] - r[0] <= 0.85 * il))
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


def read_staff(gray, ys, x0, x1, size=1.0, ylim=None):
    """[{heads, stem, up, base, dotted, dot_x, beam}] 또는 None(확실히 읽지 못함)."""
    from .ink_check import _flag_strokes
    from types import SimpleNamespace
    il = _il(ys)
    heads = find_heads(gray, ys, x0, x1, size)
    for z_ in ((1.1, 1.2) if size < 0.95 else ()):          # 작은 음표는 흰 머리가 검은 머리만큼 작지 않을 수 있다
        heads += [h for h in find_heads(gray, ys, x0, x1, size * z_) if not any(abs(h[0] - q[0]) < 0.75 * il and abs(h[1] - q[1]) < 0.36 * il for q in heads)]
        heads.sort()
    if ylim:                                             # 위아래 보표에 딸린 음은 뺀다
        heads = [h for h in heads if ylim[0] < h[1] < ylim[1]]
    if not heads or len(heads) > 60:
        return None
    opts = []
    for hd in heads:
        u, d = _stem_of(gray, hd, il, True), _stem_of(gray, hd, il, False)
        opts.append([q for q in (("u", u), ("d", d)) if q[1]])
    # 기둥 없는 머리는 화음의 반대쪽에 붙은 머리(2도)일 수 있다 — 여기서는 버리지 않고 물러난다
    lone = [h for h, o in zip(heads, opts) if not o]
    heads2, opts2 = [h for h, o in zip(heads, opts) if o], [o for o in opts if o]
    if not heads2:
        return None
    amb = [i for i, o in enumerate(opts2) if len(o) == 2]
    if len(amb) > 4:
        return None
    res = []
    for pick in itertools.product((0, 1, 2), repeat=len(amb)):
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
                c["base"] = 4 * 2 ** min(2, _flag_strokes(gray, e, il) or 0)
        for c in ch:
            dx = [_dot(gray, h, il, c["up"]) for h in c["heads"]]
            dx = [q for q in dx if q is not None]
            c["dotted"], c["dot_x"] = bool(dx), (dx[0] if dx else None)
        res.append(ch)
    return res, lone


def _len(base, dotted):
    return 4.0 / base * (1.5 if dotted else 1.0)


def _voices(ch, rests, cap, il):
    """화음·쉼표를 성부로 나눈다: (믿음 3~1, [(화음 목록, 쉼표 목록)]) 또는 None. 박자가 꼭 맞는 것만."""
    L = lambda cs, rs: sum(_len(c["base"], c["dotted"]) for c in cs) + sum(r.quarter_length() for r in rs)
    xs = sorted(c["stem"][0] + (-0.6 if c["up"] else 0.6) * il for c in ch)
    clash = any(b - a < 0.9 * il for a, b in zip(xs, xs[1:]))
    n = len(rests)
    subs = [[r for i, r in enumerate(rests) if k >> i & 1] for k in range(2 ** n)] if n <= 4 else [list(rests)]
    subs.sort(key=lambda s: -len(s))
    if not clash:
        for s in subs:
            if abs(L(ch, s) - cap) < 0.01:
                return 3, [(ch, s)]
    up, dn = [c for c in ch if c["up"]], [c for c in ch if not c["up"]]
    if up and dn:
        for a in subs:
            if abs(L(up, a) - cap) > 0.01:
                continue
            for b in subs:
                if not any(r in a for r in b) and abs(L(dn, b) - cap) < 0.01:
                    return 3, [(up, a), (dn, b)]
        # 한 성부는 마디를 채우고, 다른 성부는 가운데에서 들어온다(쉼표를 적지 않은 피아노 악보)
        for main, part in ((up, dn), (dn, up)):
            for a in subs:
                if len(a) != len(rests) or abs(L(main, a) - cap) > 0.01:
                    continue
                k = _fits(main, a, part, cap, il)
                if k:
                    return k, [(main, a), (part, [])] if main is up else [(part, []), (main, a)]
    return None


def _fits(main, rs, part, cap, il):
    """part의 음마다 같은 자리에 선 main의 음과 시각이 맞고, 끝이 마디 끝이나 main의 어느 음 앞에 닿는가."""
    seq = sorted([(sum(h[0] for h in c["heads"]) / len(c["heads"]), _len(c["base"], c["dotted"])) for c in main]
                 + [(r.src_bbox[0] + r.src_bbox[2] / 2.0, r.quarter_length()) for r in rs])
    on, t = [], 0.0
    for x, d in seq:
        on.append((x, t))
        t += d
    end = None
    for c in part:
        x = sum(h[0] for h in c["heads"]) / len(c["heads"])
        near = [q for q in on if abs(q[0] - x) < 1.3 * il]
        if near:
            t0 = min(near, key=lambda q: abs(q[0] - x))[1]
            if end is not None and abs(t0 - end) > 0.01 and t0 < end:
                return 0
        elif end is not None:
            t0 = end
        else:
            return 0
        end = t0 + _len(c["base"], c["dotted"])
    if abs(end - cap) < 0.01:
        return 2
    return 1 if end < cap and any(abs(end - q[1]) < 0.01 for q in on) else 0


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
    if any(e.in_triplet and getattr(e, "tup_src", None) is not None for e in old) or any(e.kind == "note" and e.duration_base == 1 for e in old):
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
    got = read_staff(gray, ys, x0, b[1] - 0.3 * il, size,
                     ((grp[sn - 2][4] + ys[0]) / 2.0 if sn > 1 else -1e9, (ys[4] + grp[sn][0]) / 2.0 if sn < len(grp) else 1e9))
    if not got:
        return False
    from score.editing import _capacity_of
    cap = _capacity_of(score, m)
    rests = sorted((e for e in old if e.kind == "rest" and e.src_bbox), key=lambda e: e.src_bbox[0])
    best = None
    for ch in got[0]:
        v = _voices(ch, rests, cap, il)
        if v and (best is None or v[0] > best[0]):
            best = v
    if best is None:
        return False
    best = best[1]
    notes = [e for e in old if e.kind == "note" and e.src_bbox]
    cl = ((getattr(score, "staff_clefs", None) or {}).get(m.system) or [])
    clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
    for e in sorted(old, key=lambda e: e.src_x or 0):
        if e.clef_change:
            return False
    ks = _alter_map(score.key_at(m.number))
    cg = max([e.chord_group for q in score.measures for e in q.elements if e.chord_group is not None] + [0]) + 1
    bg = max([e.beam_group for q in score.measures for e in q.elements if e.beam_group is not None] + [0]) + 1
    vbase = min((e.voice_no for e in old), default=1)
    used, new, fresh, bmap = set(), [], [], {}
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
                e.double_dot = e.in_triplet = False
                e.beam_group = bmap[c["beam"]] if c["beam"] is not None else -1
                e.stem_dir_img = "up" if c["up"] else "down"
                if not same:
                    e.src_beams = None
                e.src_stem = c["stem"]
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
    if fresh:
        from types import SimpleNamespace
        from .ink_check import recover_accidentals
        try:
            recover_accidentals(SimpleNamespace(measures=[m]), gray, staff_groups)
        except Exception:
            pass
    return True


def snapshot(score, m):
    return (list(m.elements), [(e, dict(vars(e))) for e in m.elements], list(score.arcs), [(a, a.start, a.stop) for a in score.arcs],
            getattr(m, "unexplained_heads", None), list(getattr(score, "ink_blobs", None) or []), list(getattr(score, "suggestions", None) or []))


def restore(score, m, s):
    m.elements[:] = s[0]
    for e, d in s[1]:
        vars(e).clear()
        vars(e).update(d)
    score.arcs[:] = s[2]
    for a, p, q in s[3]:
        a.start, a.stop = p, q
    m.unexplained_heads, score.ink_blobs, score.suggestions = s[4], s[5], s[6]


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
                    while kx < 2.5 * il and gray[int(round(y + k * s * kx)), int(x + s * kx)] < _DARK:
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


def drop_false_keys(score, staff_groups):
    """[v10.05] 화음 앞의 임시표들을 새 조표로 읽은 것(오페라의 유령 24마디: ♭ 둘) → 마디선과 첫 음 사이에 조표가 들어갈 자리가 없으면 지운다."""
    from score.model import _alter_map
    out = []
    ms = sorted(score.measures, key=lambda q: q.number)
    for i, m in enumerate(ms):
        if m.key_change is None or i == 0 or ms[i - 1].system != m.system or not getattr(m, "_src_bounds", None):
            continue
        grp = (staff_groups or {}).get(m.system)
        xs = [e.src_bbox[0] for e in m.elements if e.src_bbox and not e.is_grace]
        if not grp or not xs or m.key_change == 0:
            continue
        il = _il(grp[0])
        if min(xs) - m._src_bounds[0] >= (0.75 * abs(m.key_change) + 0.6) * il:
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
