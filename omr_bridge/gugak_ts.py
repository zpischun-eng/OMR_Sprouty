"""[v10.02] 곡 가운데에서 바뀌는 국악식 박자표(숫자 위·음표 아래) — 천재교육 수심가(6·3·7·4·5·8 / ♩.)·엮음수심가(15·12·18·21·24·42 / ♪).

Audiveris는 이런 박자표를 모른다: 아래 음표를 마디의 첫 음(라4)으로 읽거나 통째로 버린다. 그래서 원본에서 직접 찾는다.
  find   오선 셋째 칸(라4 자리)의 머리마다, 바로 위 오선 두 칸에 박자표 숫자가 꼭 맞는지 본다
  apply  그 자리로 읽힌 음표·쉼표를 지우고, 마디마다 박자 바뀜(time_sig_change·ts_printed)과 원본 자리를 적는다
숫자는 '오선까지 그린 글꼴 숫자'와 원본을 그대로 겹쳐 비교하므로, 오선이 숫자를 지나며 생기는 조각에 흔들리지 않는다."""
import numpy as np
import cv2

_T = {}


def _tmpl(text, il, lw, dy=0):
    """오선 세 줄 위에 글꼴 숫자를 그린 그림(높이: 첫째 줄 0.1칸 위 ~ 셋째 줄). 숫자 양옆 0.2칸은 빈 오선."""
    k = (text, round(il, 1), lw, dy)
    if k not in _T:
        from PIL import Image, ImageDraw
        from score import smufl
        f = smufl.get_match_font(int(round(4 * il)))
        s = "".join(smufl.GLYPHS["timeSig"][c] for c in text)
        w = int(5 * il)
        im = Image.new("L", (w, int(4 * il)), 0)
        ImageDraw.Draw(im).text((w / 2.0, (2 + dy) * il), s, font=f, fill=255, anchor="mm")
        a = np.array(im)
        xs = np.nonzero((a > 110).any(axis=0))[0]
        if not len(xs):
            _T[k] = None
            return None
        a = a[int(round(0.9 * il)):int(round(3.0 * il)), max(0, xs[0] - int(0.2 * il)):xs[-1] + 1 + int(0.2 * il)].copy()
        for j in range(2):
            y = int(round((0.1 + j) * il))
            a[max(0, y - lw // 2):y - lw // 2 + lw] = 255
        _T[k] = a
    return _T[k]


def _read(zone, il, lw, wd=None):
    """zone(잉크=255)에서 잘 맞는 수부터 [(점수, 수, 가운데 x)]. wd: 숫자 잉크의 폭(한 자리·두 자리를 가른다)."""
    out = []
    for n in range(2, 61):
        best = (0.0, 0.0)
        for f, dy in ((0.94, 0), (1.0, 0), (1.06, 0), (1.0, 0.14)):       # (마지막: 숫자가 조금 낮게 찍힌 줄 — 수심가 5째 줄)
            t = _tmpl(str(n), il * f, lw, dy)
            if t is None or (wd is not None and abs(t.shape[1] - 2 * int(0.2 * il * f) - wd) > 0.35 * il):
                continue
            if f != 1.0:
                t = cv2.resize(t, (t.shape[1], int(round(2.1 * il))))
            if t.shape[1] >= zone.shape[1] or t.shape[0] > zone.shape[0]:
                continue
            r = cv2.matchTemplate(zone, t, cv2.TM_CCOEFF_NORMED)
            _a, v, _b, p = cv2.minMaxLoc(r)
            if v > best[0]:
                best = (float(v), p[0] + t.shape[1] / 2.0)
        out.append((best[0], n, best[1]))
    out.sort(reverse=True)
    return out


def find(gray, staff_groups):
    """[{sid, sn, N, base, dot, x(숫자 가운데), hx, dx, box, near}] — 보표가 하나인 줄만."""
    from .finetune import _runs
    from .ink_check import _stem_dir, _blob_flag_strokes
    H, W = gray.shape[:2]
    out = []
    for sid, grp in sorted((staff_groups or {}).items()):
        if len(grp) != 1:
            continue
        ys = grp[0]
        il = (ys[4] - ys[0]) / 4.0
        if il < 8 or ys[0] < il:
            continue
        lw = max(1, int(round(0.11 * il)))
        y0, y1 = int(round(ys[2] + 0.2 * il)), int(round(ys[3] - 0.2 * il))
        cols = (gray[y0:y1] < 140).mean(axis=0) > 0.6
        for a, b in _runs(cols):
            if not 0.6 * il <= b - a <= 1.5 * il:
                continue
            hx = (a + b - 1) / 2.0
            za, zb = int(max(0, hx - 2.3 * il)), int(min(W, hx + 2.3 * il))
            zone = (gray[int(round(ys[0] - 0.3 * il)):int(round(ys[2] + 0.2 * il)), za:zb] < 140).astype(np.uint8) * 255
            # 빠른 거르기: 숫자 자리(위 두 칸)에 굵은 잉크가 있어야 한다
            q = gray[int(ys[0] + 0.2 * il):int(ys[2] - 0.2 * il), int(hx - 0.8 * il):int(hx + 0.8 * il)] < 140
            if not q.size or q.mean() < 0.2:
                continue
            # 숫자 잉크의 가로 폭: 오선 사이 두 칸에서 머리 위 열부터 0.6칸 넘게 비지 않는 곳까지
            r_ = np.r_[int(ys[0] + 0.2 * il):int(ys[1] - 0.12 * il), int(ys[1] + 0.2 * il):int(ys[2] - 0.12 * il)]
            ink = (gray[r_, za:zb] < 140).any(axis=0)
            ink &= (gray[int(ys[0]):int(ys[4]) + 1, za:zb] < 140).mean(axis=0) < 0.93        # 바로 앞 마디선은 뺀다
            on = _runs(ink)
            c_ = min(range(len(on)), key=lambda j: max(on[j][0] - (hx - za), (hx - za) - on[j][1], 0)) if on else None
            if c_ is None:
                continue
            i0 = i1 = c_
            while i0 > 0 and on[i0][0] - on[i0 - 1][1] <= 0.62 * il:
                i0 -= 1
            while i1 < len(on) - 1 and on[i1 + 1][0] - on[i1][1] <= 0.62 * il:
                i1 += 1
            sc = _read(zone, il, lw, on[i1][1] - on[i0][0])
            v, N, zx = sc[0]
            if (v < 0.72 and not (v >= 0.64 and v - sc[1][0] >= 0.09)) or abs(za + zx - hx) > 1.1 * il:
                continue
            box = (int(a), int(ys[2] + 0.1 * il), int(b), int(ys[3] - 0.05 * il))
            sd = _stem_dir(gray, box, il)
            k = _blob_flag_strokes(gray, box, sd, il) if sd is not None else -1
            base = 2 if sd is None else {0: 4, 1: 8, 2: 16}.get(k)
            dz = [r for r in _runs((gray[y0:y1, b:int(min(W, b + 1.3 * il))] < 140).mean(axis=0) > 0.3) if 0.15 * il <= r[1] - r[0] <= 0.6 * il]
            out.append({"sid": sid, "sn": 1, "N": N, "score": v, "base": base, "dot": len(dz) == 1 and dz[0][0] > 0, "x": za + zx, "hx": hx, "sd": sd,
                        "dx": b + (dz[0][0] + dz[0][1] - 1) / 2.0 if len(dz) == 1 else None, "box": box,
                        "near": [(n, round(s, 3)) for s, n, _x in sc[:4]]})
    return out


def _double_bar(gray, ys, x, il):
    """박자표(숫자 가운데 x) 바로 앞의 가는 겹세로줄 (왼쪽 줄 x, 오른쪽 줄 x) 또는 None."""
    from .finetune import _runs
    a = int(max(0, x - 3.6 * il))
    c = (gray[int(ys[0]):int(ys[4]) + 1, a:int(x - 0.5 * il)] < 140).mean(axis=0) > 0.93
    r = _runs(c)
    if len(r) == 2 and all(q[1] - q[0] <= 0.35 * il for q in r) and 0.2 * il <= r[1][0] - r[0][0] <= 0.9 * il:
        return a + (r[0][0] + r[0][1] - 1) / 2.0, a + (r[1][0] + r[1][1] - 1) / 2.0
    return None


def apply(score, gray, staff_groups):
    """찾은 박자표가 둘 이상(또는 앞 쪽에서 이미 국악식으로 이어지는 곡)일 때만 넣는다. 반환: 알림에 쓸 [(마디, N, base, dot)]."""
    det = [d for d in find(gray, staff_groups) if d["base"]]
    if len(det) < 2 or len({(d["base"], d["dot"]) for d in det}) > 2:
        return []
    ms = sorted(score.measures, key=lambda m: m.number)
    first_no = ms[0].number
    boxes, tails, done, gone = [], [], [], set()
    for d in det:
        ys = staff_groups[d["sid"]][0]
        il = (ys[4] - ys[0]) / 4.0
        row = [m for m in ms if m.system == d["sid"] and m in score.measures and getattr(m, "_src_bounds", None)]
        m = next((q for q in row if q._src_bounds[0] - 0.8 * il <= d["x"] < q._src_bounds[1] - 0.8 * il), None)
        if m is None and row and d["x"] < row[0]._src_bounds[0]:
            m = row[0]                                       # 줄 머리(마디 자리는 첫 음부터 재므로 박자표가 그 앞에 있다)
        if m is None:
            if not row or d["x"] < row[-1]._src_bounds[1] - 0.8 * il:
                continue
        x0, x1 = min(d["x"] - 1.35 * il, d["hx"] - 0.8 * il), max(d["x"] + 1.35 * il, d["hx"] + 0.8 * il)
        db = _double_bar(gray, ys, d["x"], il)
        if db:                                               # 겹세로줄 자리에 음표 머리로 읽힌 것도 지운다(엮음수심가 2·9마디)
            x0 = min(x0, db[0] - 0.4 * il)
        if m is not None:
            for e in list(m.elements):
                if not e.src_bbox:
                    continue
                cx, cy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
                if x0 <= cx <= x1 and ys[0] - 0.4 * il <= cy <= ys[3] + 0.4 * il and (
                        e.kind == "rest" or cy < ys[2] or abs(cx - d["hx"]) < 0.5 * il or (db and cx < db[1] + 0.8 * il)):
                    m.elements.remove(e)
                    gone.add(id(e))
        b = d["box"]
        boxes.append((d["sid"], 1, (b[0], b[1], b[2] - b[0], b[3] - b[1])))
        k = row.index(m) if m is not None else len(row)
        if k > 0 and db:
            if row[k - 1].end_barline == "normal":
                row[k - 1].end_barline = "double"
        g = (d["hx"], d["dx"] if d["dot"] else None, d["x"])
        if m is None or (m is row[-1] and len(row) > 1 and not m.elements and d["x"] - m._src_bounds[0] < 4 * il):
            tails.append((d, g))                             # 줄 끝 예고 박자표 — 빈 마디는 지운다
            if m is not None:
                score.measures.remove(m)
                for q in score.measures:
                    if q.number > m.number:
                        q.number -= 1
                for bl in getattr(score, "ink_blobs", None) or []:
                    if isinstance(bl.get("measure"), int) and bl["measure"] > m.number:
                        bl["measure"] -= 1
            continue
        beats, bt = (d["N"] * 3, d["base"] * 2) if d["dot"] else (d["N"], d["base"])
        sym = "gugak:%d:%d:%d" % (d["N"], d["base"], int(d["dot"]))
        m.ts_printed = (beats, bt, sym)
        m.ts_src_x, m.ts_g = float(d["x"]), g
        m.target_capacity = None
        if m.number == first_no:
            score.beats, score.beat_type, score.ts_symbol, score.time_sig_known = beats, bt, sym, True
            h = score.header_x = getattr(score, "header_x", None) or {}
            h.setdefault(d["sid"], {}).setdefault(1, {})["time"] = float(d["x"])
            m.time_sig_change = None
        else:
            m.time_sig_change = (beats, bt)
        done.append((m, d))
    if not done:
        return []
    for a in list(score.arcs):
        if id(a.start) in gone or id(a.stop) in gone:
            score.arcs.remove(a)
            o = a.stop if id(a.start) in gone else a.start
            if a.kind == "tie":
                if id(a.start) in gone:
                    o.tie_stop = False
                else:
                    o.tie_start = False
    for m in score.measures:                                  # 박자를 몰라 줄마다 짐작해 둔 용량은 버린다
        m.target_capacity = None
    h = score.header_x = getattr(score, "header_x", None) or {}
    for d, g in tails:
        q = h.setdefault(d["sid"], {}).setdefault(1, {})
        q["tail_ts"] = float(d["x"])
        last = max((m for m in score.measures if m.system == d["sid"]), key=lambda m: m.number, default=None)
        if last is not None:
            last.ts_tail_g = g
    score._gugak_boxes = boxes
    score._gugak_inner = True
    return [(m.number, d["N"], d["base"], d["dot"]) for m, d in done]
