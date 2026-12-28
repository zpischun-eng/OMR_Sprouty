"""[v10.02] 원본에서 작은 음표(앞꾸밈음)를 직접 찾아 악보와 맞춘다 — 천재교육 종금종금종금새야(빔으로 묶인 16분 둘)·자진농부가.

Audiveris는 빔으로 묶인 꾸밈음의 '두 기둥 사이 빈칸'을 큰 머리로, 작은 머리를 보통 음으로 읽곤 한다. 여기서는 작은 머리마다
위로 뻗은 짧은 기둥과 그 끝(빔·꼬리)을 재고, 둘 다 있을 때만 꾸밈음으로 본다. 원본에 있는데 악보에 없으면 넣고,
그 묶음 안에 잘못 들어간 보통 음은 지운다."""
import numpy as np
import cv2
from .finetune import _il, _runs, slash_line


def _stem_up(ink, box, il, soft, lines):
    """작은 머리 오른쪽 위의 기둥 (x, 위 끝 y) 또는 None. soft: 1픽셀 회색 기둥까지 센 잉크."""
    x0, y0, x1, y1 = box
    H, W = ink.shape
    best = None
    for c in range(int(x1 - 0.22 * il), int(x1 + 0.12 * il) + 1):
        if not 1 <= c < W - 1:
            continue
        y, gap = int(y0 + 0.3 * (y1 - y0)), 0
        top = y
        while y > 0 and gap <= 2:
            y -= 1
            if soft[y, c - 1:c + 2].any():
                top, gap = y, 0
            else:
                gap += 1
        if y0 - top < 1.0 * il:
            continue
        n = soft[top:y0, c].mean()
        if best is None or (round(n, 2), y0 - top) > best[0]:
            best = ((round(n, 2), y0 - top), c, top)
    if best is None or best[0][0] < 0.75 or not 1.0 * il <= best[0][1] <= 2.9 * il:
        return None
    c, top = best[1], best[2]
    # 기둥은 가늘다: 머리 바로 위 절반에서 양옆이 비어 있다(빗금·오선은 조금)
    rr = [r for r in range(int(y0 - 0.62 * il), int(y0 - 0.22 * il)) if r >= 0 and all(abs(r - ly) > 0.13 * il for ly in lines)]
    if rr and min(ink[rr, max(0, c - int(0.35 * il)):max(1, c - int(0.18 * il))].mean(), ink[rr, c + int(0.18 * il):c + int(0.35 * il)].mean()) > 0.5:
        return None
    ya, yb, o = y1 + 2, int(y1 + 0.7 * il), int(0.25 * il)                                    # 아래로도 가늘게 이어지면 ♯·마디선
    if yb > ya and c + o < W and (soft[ya:yb, max(0, c - 1):c + 2].any(axis=1) & ~ink[ya:yb, c + o] & ~ink[ya:yb, max(0, c - o)]).mean() > 0.8:
        return None
    return float(c), int(top)


def find(gray, ys, x0=0, x1=None):
    """한 보표의 꾸밈음 묶음 [[{box, cx, cy, sx, top}…], 빔 수, 꼬리 수, 빗금] 목록."""
    H, W = gray.shape[:2]
    il = _il(ys)
    x1 = W if x1 is None else x1
    ya, yb = int(max(0, ys[0] - 4.5 * il)), int(min(H, ys[4] + 3 * il))
    ink, soft = gray[ya:yb, x0:x1] < 140, gray[ya:yb, x0:x1] < 215
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(0.52 * il))), max(3, int(round(0.42 * il)))))
    op = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, k)
    n, _l, st, cc = cv2.connectedComponentsWithStats(op, 8)
    hs = []
    for j in range(1, n):
        x, y, w, h, a = (int(v) for v in st[j])
        if not (0.6 * il <= w <= 1.02 * il and 0.45 * il <= h <= 0.86 * il and a >= 0.6 * w * h):
            continue
        s = _stem_up(ink, (x, y, x + w, y + h), il, soft, [ly - ya for ly in ys])
        if s:
            hs.append({"box": (x + x0, y + ya, x + w + x0, y + h + ya), "cx": float(cc[j][0]) + x0, "cy": float(cc[j][1]) + ya, "sx": s[0] + x0, "top": s[1] + ya})
    hs.sort(key=lambda q: q["cx"])
    out, i = [], 0

    def thick(c, t0, t1):
        """열 c에서 두께 0.16~0.55칸인 잉크 토막들."""
        col = gray[int(t0):int(t1), int(c)] < 140
        r = []
        for p, q in _runs(col):
            if 0.16 * il <= q - p <= 0.6 * il:
                r.append((p + int(t0), q + int(t0)))
            elif 0.6 * il < q - p <= 1.2 * il:               # 오선이 두 빔 사이 틈을 메워 한 덩어리(오 내 사랑 26마디) — 위아래 0.28칸이 각각 빔
                w = int(round(0.28 * il))
                r += [(p + int(t0), p + w + int(t0)), (q - w + int(t0), q + int(t0))]
        return r
    while i < len(hs):
        g = [hs[i]]
        nb = 0
        while i + 1 < len(hs) and 0.6 * il <= hs[i + 1]["sx"] - g[-1]["sx"] <= 1.9 * il and abs(hs[i + 1]["top"] - g[-1]["top"]) < 0.9 * il:
            a, b = g[-1], hs[i + 1]
            cnt, tk, gp = [], [], []
            for f in (0.25, 0.4, 0.6, 0.75):
                t = a["top"] + f * (b["top"] - a["top"])
                r = thick(a["sx"] + f * (b["sx"] - a["sx"]), t - 0.35 * il, t + 1.25 * il)
                cnt.append(len(r))
                tk += [q - p for p, q in r]
                gp += [(q[0] + q[1] - p[0] - p[1]) / 2.0 for p, q in zip(r, r[1:])]
            c = int(np.median(cnt))
            if c < 1:
                break
            nb = max(nb, c)
            a["beam"] = b["beam"] = (float(np.median(tk)), float(np.median(gp)) if gp else 0.55 * il)
            g.append(b)
            i += 1
        i += 1
        fl = 0
        a = g[0]
        if len(g) == 1:                                       # [v10.06] 빔 바로 밑의 꾸밈음: 옅은 틈을 건너 빔까지 이어 재지 않게(자진농부가 1마디)
            cx_, y_ = int(round(a["sx"])), int(a["box"][1] - 0.1 * il)
            while y_ > a["top"] and gray[y_, max(0, cx_ - 1):cx_ + 2].min() < 180:
                y_ -= 1
            if y_ - a["top"] > 0.3 * il and a["box"][1] - y_ > 1.2 * il:
                a["top"] = y_ + 1
        if len(g) == 1:                                       # 꼬리: 기둥 끝 오른쪽 0.15~0.6칸에 비스듬한 굵은 잉크
            c = int(a["sx"] + 0.3 * il)
            t0, t1 = int(max(0, a["top"] - 0.1 * il)), int(a["top"] + 1.3 * il)
            r = [q for q in _runs(gray[t0:t1, min(W - 1, c)] < 140) if q[1] - q[0] >= 0.14 * il]
            r = [q for q in r if not any(abs((q[0] + q[1]) / 2.0 + t0 - ly) < 0.12 * il for ly in ys) or q[1] - q[0] > 0.25 * il]
            fl = 1 if r else 0
            tp = []                                           # 진짜 꼬리는 기둥 끝에서 오른쪽 아래로 흘러내린다 → 2(또렷함)
            for f in (0.14, 0.27, 0.42):
                q = _runs(gray[t0:int(a["top"] + 1.5 * il), min(W - 1, int(a["sx"] + f * il))] < 140)
                q = [v for v in q if v[1] - v[0] > 0.15 * il or min(abs((v[0] + v[1]) / 2.0 + t0 - ly) for ly in ys) > 0.14 * il]
                tp.append(max(q, key=lambda v: v[1] - v[0]) if q else None)
            if all(tp) and tp[0][1] - tp[0][0] >= 0.25 * il and any(      # (기둥 끝이 오선에 닿으면 위쪽 가장자리 대신 아래쪽으로)
                    tp[0][z] < tp[1][z] < tp[2][z] and 0.12 * il <= tp[2][z] - tp[0][z] <= 0.9 * il for z in (0, 1)):
                fl = 2
            if not fl:
                continue
        bx = a["box"]
        slash = slash_line(gray, ys, int(round(a["sx"])), a["top"], (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0, bx[3] - bx[1])
        out.append((g, nb, fl, slash))
    return out


def from_glyphs(glyphs, gray, ys, x0=0, x1=1e9, ylim=None):
    """[v10.30] PDF 음악 글꼴의 작은 머리 + 작은 꼬리 → find와 같은 꼴. 그림에서 재기에는 너무 작게 찍힌 앞꾸밈음(사랑해도 될까요 — 보통 음의 절반)."""
    il = _il(ys)
    out = []
    hs = [g for g in glyphs if g["key"] == "head" and 0.4 <= g["size"] <= 0.78]
    fl = [g for g in glyphs if g["key"].startswith("flag") and g["key"].endswith("u") and g["size"] <= 0.8]
    big = sum(1 for g in glyphs if g["key"] == "head" and g["size"] > 0.85)
    if not hs or big < 3 * len(hs):
        return out
    ink = gray < 150

    def stem(h):
        """작은 머리 오른쪽 끝에서 위로 뻗은 기둥 (x, 위 끝)."""
        best = None
        for c in range(int(h["x1"] - 0.25 * il), int(h["x1"] + 0.15 * il) + 1):
            y = int((h["y0"] + h["y1"]) / 2.0)
            while 1 < y and 0 < c < ink.shape[1] and ink[y - 1, c]:
                y -= 1
            if best is None or y < best[1]:
                best = (c, y)
        return best if best and 0.9 * il < h["y0"] - best[1] + 0.3 * il < 3.0 * il else None
    ps, i = sorted((h for h in hs if x0 <= (h["x0"] + h["x1"]) / 2.0 <= x1 and ys[0] - 4.5 * il <= h["y0"] <= ys[4] + 3.5 * il), key=lambda h: h["x0"]), 0
    while i < len(ps):                                       # [v10.40] 빔으로 묶인 작은 음(사랑하기 때문에 33마디)
        g, nb = [], 0
        while i < len(ps):
            s = stem(ps[i])
            if s is None or any(abs(q["x0"] - ps[i]["x1"]) < 0.3 * il and 0 < ps[i]["y1"] - q["y0"] < 3 * il for q in fl):
                break
            q = {"box": tuple(int(round(ps[i][k])) for k in ("x0", "y0", "x1", "y1")), "cx": (ps[i]["x0"] + ps[i]["x1"]) / 2.0, "cy": (ps[i]["y0"] + ps[i]["y1"]) / 2.0,
                 "sx": float(s[0]), "top": float(s[1])}
            if g:
                p = g[-1]
                if not 0.4 * il < q["sx"] - p["sx"] < 2.0 * il or abs(q["top"] - p["top"]) > 0.9 * il:
                    break
                c, t = int((q["sx"] + p["sx"]) / 2.0), (q["top"] + p["top"]) / 2.0
                r = [v for v in _runs(ink[int(max(0, t - 0.25 * il)):int(t + 1.1 * il), c]) if v[1] - v[0] >= 0.12 * il]
                if not r or r[0][0] > 0.45 * il:
                    break
                k = max(1, min(3, len(r) if len(r) > 1 else int(round((r[0][1] - r[0][0]) / (0.35 * il)))))
                nb = max(nb, k)
                p["beam"] = q["beam"] = (0.25 * il, 0.38 * il)
            g.append(q)
            i += 1
        if len(g) > 1:
            if ylim is None or all(ylim[0] < q["cy"] < ylim[1] for q in g):
                out.append((g, nb, 0, False))
        elif not g:
            i += 1
    for h in hs:
        cx, cy = (h["x0"] + h["x1"]) / 2.0, (h["y0"] + h["y1"]) / 2.0
        if not x0 <= cx <= x1 or not ys[0] - 4.5 * il <= cy <= ys[4] + 3.5 * il or (ylim and not ylim[0] < cy < ylim[1]):
            continue
        f = next((q for q in fl if abs(q["x0"] - h["x1"]) < 0.3 * il and 0.6 * il < cy - q["y0"] < 3.0 * il), None)
        if f is None:
            continue
        sx, top = float(f["x0"]) + 1.0, float(f["y0"])
        slash = slash_line(gray, ys, int(round(sx)), int(top), cx, cy, h["y1"] - h["y0"])
        out.append(([{"box": (h["x0"], h["y0"], h["x1"], h["y1"]), "cx": cx, "cy": cy, "sx": sx, "top": top}], 0, 2, slash))
    return out


def sync(score, gray, staff_groups, blobs=None, singles=False, groups=None):
    """빔으로 묶인 꾸밈음을 원본대로 맞춘다. 반환: 고친 마디 번호들."""
    from score.model import Element, _alter_map
    from .ink_check import _DIA_TOP, _STEP
    clefs = getattr(score, "staff_clefs", None) or {}
    nxt = max([e.beam_group for m in score.measures for e in m.elements if getattr(e, "beam_group", None) is not None] + [0]) + 1
    done = []
    rows = {}
    for m in score.measures:
        rows.setdefault(m.system, []).append(m)
    for sid, ms in rows.items():
        for sn, ys in enumerate((staff_groups or {}).get(sid) or [], 1):
            il = _il(ys)
            if il < 8:
                continue
            al = [(m, e) for m in ms for e in m.elements if e.staff_no == sn and e.src_bbox]
            for g, nb, fl, slash in (find(gray, ys) if groups is None else groups(sid, sn, ys)):
                gx0, gx1 = g[0]["box"][0], g[-1]["box"][2]
                gy0, gy1 = min(q["top"] for q in g), max(q["box"][3] for q in g)

                def cen(e):
                    return e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
                mains = [(m, e) for m, e in al if e.kind == "note" and not e.is_grace and e in m.elements and e.src_bbox[2] >= 1.05 * il
                         and cen(e)[0] > gx1 + 0.1 * il and e.src_bbox[0] - gx1 < 3.0 * il
                         and not (gx0 - 0.3 * il <= cen(e)[0] <= gx1 - 0.1 * il and gy0 - 0.4 * il <= cen(e)[1] <= gy1 + 0.2 * il)]
                if not mains and len(g) > 1:                 # 본음까지 통째로 놓친 마디(오 내 사랑 30마디): 꾸밈음부터 넣어 둔다
                    m = next((q for q in ms if getattr(q, "_src_bounds", None) and q._src_bounds[0] < gx0 and gx1 < q._src_bounds[1]
                              and not any(e.staff_no == sn and e.kind == "note" for e in q.elements)), None)
                    main = None
                elif not mains:
                    continue
                else:
                    m, main = min(mains, key=lambda t: t[1].src_bbox[0])
                if m is None:
                    continue
                for b in blobs or []:                        # 꾸밈음 머리의 잉크는 '못 읽은 음'이 아니다
                    if len(g) > 1 and b.get("kind") in ("head", "other", "dot") and any(
                            abs((b["box"][0] + b["box"][2]) / 2.0 - q["cx"]) < 0.4 * il and abs((b["box"][1] + b["box"][3]) / 2.0 - q["cy"]) < 0.4 * il for q in g):
                        b["kind"] = "used"
                if (getattr(main, "cue", None) or 1.0) < 0.8:      # (조금 작게 찍은 악보 0.85는 보통 음이다 — 나의 태양 6마디)
                    continue
                have = [e for e in m.elements if e.is_grace and e.staff_no == sn and e.src_bbox and any(
                    abs(cen(e)[0] - q["cx"]) < 0.45 * il and abs(cen(e)[1] - q["cy"]) < 0.45 * il for q in g)]
                false = [e for m_, e in al if m_ is m and e.kind == "note" and not e.is_grace and e is not main and e in m.elements
                         and gx0 - 0.35 * il <= cen(e)[0] <= gx1 + 0.05 * il and gy0 - 0.4 * il <= cen(e)[1] <= gy1 + 0.2 * il]
                if len(g) == 1 and singles and (slash or fl == 2) and not have and not false and main is not None and not any(
                        e.kind in ("note", "rest") and not e.is_grace and e.src_bbox and abs(cen(e)[0] - g[0]["cx"]) < 0.9 * il
                        for m_, e in al if m_ is m):
                    pass                                     # 빗금까지 또렷한 홑 꾸밈음인데 앞 단계가 놓쳤다(빔 밑의 꾸밈음 — 자진농부가 1마디)
                elif len(g) == 1:
                    if have or not false or len(false) > 1 or false[0].src_bbox[2] > 1.05 * il or getattr(false[0], "cue", None) or any(
                            e is not false[0] and e.kind == "note" and not e.is_grace and abs(cen(e)[0] - g[0]["cx"]) < 1.0 * il
                            for m_, e in al if m_ is m):     # (작은 음표로 찍은 다른 성부는 큰 음과 같은 자리에 선다 — 꾸밈음이 아니다)
                        continue                             # 홑 꾸밈음은 다른 단계가 맡는다 — 작은 머리가 보통 음으로 읽힌 것만 고친다
                for e in m.elements:                         # 작은 머리를 앞 음의 점으로 읽은 것(종금 1마디)
                    if e.kind == "note" and not e.is_grace and e.dotted and e.src_bbox and e.staff_no == sn and len(g) > 1 \
                            and 0 < gx0 - (e.src_bbox[0] + e.src_bbox[2]) < 2.2 * il and abs(cen(e)[1] - g[0]["cy"]) < 0.8 * il \
                            and not (gray[int(cen(e)[1] - 0.7 * il):int(cen(e)[1] + 0.35 * il), int(e.src_bbox[0] + e.src_bbox[2] + 0.15 * il):int(gx0 - 0.1 * il)] < 140).all(axis=0).any():
                        z = gray[int(cen(e)[1] - 0.75 * il):int(cen(e)[1] + 0.3 * il), int(e.src_bbox[0] + e.src_bbox[2] + 0.15 * il):int(gx0 - 0.12 * il)] < 140
                        if z.size:
                            z = z[[r for r in range(z.shape[0]) if all(abs(int(cen(e)[1] - 0.75 * il) + r - ly) > 0.13 * il for ly in ys)]]
                        if not z.size or z.sum() < 0.03 * il * il:
                            e.dotted = False
                fid = {id(e) for e in false}
                m.elements[:] = [e for e in m.elements if id(e) not in fid]
                score.arcs[:] = [a for a in score.arcs if id(a.start) not in fid and id(a.stop) not in fid]
                for f_ in false:                             # 지운 음과 화음으로 묶였던 음이 혼자 남으면 화음을 푼다
                    al_ = [e for e in m.elements if f_.chord_group not in (-1, None) and e.chord_group == f_.chord_group]
                    if len(al_) == 1:
                        al_[0].chord_group = -1
                        al_[0].src_x = al_[0].src_bbox[0]
                cl = clefs.get(sid) or []
                clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
                for q in g:
                    e = next((e for e in have if abs(cen(e)[0] - q["cx"]) < 0.45 * il and abs(cen(e)[1] - q["cy"]) < 0.45 * il), None)
                    x0, y0, x1, y1 = (int(v) for v in q["box"])
                    if e is None:
                        dia = _DIA_TOP.get(clef, 38) - int(round((q["cy"] - ys[0]) / (il / 2.0)))
                        step, octave = _STEP[dia % 7], dia // 7
                        e = Element(kind="note", duration_base=8, dotted=False, step=step, octave=octave,
                                    alter=_alter_map(score.key_at(m.number)).get(step, 0), src_bbox=(x0, y0, x1 - x0, y1 - y0),
                                    src_x=x0, staff_no=sn, voice_no=main.voice_no if main is not None else 1, synthetic=True, is_grace=True)
                        e.auto_added = True
                        m.elements.append(e)
                    e.stem_dir_img = "up"
                    e.src_stem = (q["sx"], float(q["top"]), float(q["cy"]))
                    if len(g) == 1 and slash:
                        e.grace_slash = slash
                    if len(g) > 1:
                        e.duration_base, e.beam_group = max(8, 4 * 2 ** nb), nxt
                        e.grace_plain = not (q is g[0] and slash)       # 빗금은 첫 기둥에만
                        if q is g[0] and slash:
                            e.grace_slash = slash
                        e.grace_beam, e.src_beams = q.get("beam"), None                # 원본 빔의 굵기·간격
                    e._orig = (e.step, e.octave, e.duration_base, e.src_x)
                nxt += 1
                m.elements.sort(key=lambda e: (e.src_x if e.src_x is not None else 0))
                done.append(m.number)
    return sorted(set(done))


if __name__ == "__main__":
    import sys, pickle
    for n in sys.argv[1:]:
        s, P = pickle.load(open("/tmp/claude-0/pk_%s.pk" % n, "rb"))
        for pg, (g, st, il) in enumerate(P):
            for i, (_, a, b) in enumerate(st):
                ys = [a + (b - a) * k / 4.0 for k in range(5)]
                for gr, nb, fl, sl in find(g, ys):
                    print(n, pg + 1, "sys", i, [(round(q["cx"]), round(q["cy"])) for q in gr], "beam", nb, "flag", fl, "slash", sl and [round(v) for v in sl])
