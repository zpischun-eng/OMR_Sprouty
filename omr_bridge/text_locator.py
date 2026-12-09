# omr_bridge/text_locator.py
# ---------------------------------------------------------------------------
# [v6.00] 글자 위치 찾기 — AI가 알려 준 글자(가사 음절·코드 이름)가 원본 그림의 '어디에' 있는지 찾는다.
# 글자를 읽지는 않는다(읽기는 AI). 시험: 이어도사나(가사 134음절), 여정(코드 57개 + 가사 154음절).
#   ① 글자가 될 수 없는 덩어리(대괄호·기둥·붙임줄·오선에 붙은 것)를 지운다 — 안 지우면 글자 줄이 뭉치고,
#      개수만 우연히 맞는 '거짓 일치'가 난다(이어도사나 3번 보표).
#   ② 가사: 보표 아래 글자 줄 → 세로 틈으로 음절 덩어리. 개수가 AI 음절 수와 다르면 틈 기준을 조정.
#   ③ 코드: 보표 위 가장 가까운 글자 줄(음자리표 위 마디 번호 자리는 뺀다) → AI 글자 수로 예상 너비를 잡아
#      DP로 묶는다("C#dimDm7"처럼 붙은 코드, "D m7"처럼 안에 틈이 있는 코드 때문에 틈만으로는 못 나눈다).
#   ④ 줄 상태: ok / adjusted / mismatch / not_found. mismatch·not_found 줄에는 AI 글자를 억지로 붙이지 않는다.
# 결과는 기존 PDF 글자 경로와 같은 꼴(가사 토큰·코드 글자)로 돌려, 음표에 붙이는 일은 기존 코드가 한다.
# ---------------------------------------------------------------------------
import cv2
import numpy as np


def _ccs(img, conn=8, *a, **k):
    """[v6.30] 빈 그림이면 cv2가 죽으므로 '덩어리 없음'을 돌려준다."""
    import numpy as _np, cv2 as _cv2
    if img is None or img.size == 0 or img.shape[0] < 1 or img.shape[1] < 1:
        return 1, _np.zeros((0, 0), _np.int32), _np.zeros((1, 5), _np.int32), _np.zeros((1, 2), _np.float64)
    return _cv2.connectedComponentsWithStats(_np.ascontiguousarray(img), conn, *a, **k)


ST_OK, ST_ADJUSTED, ST_MISMATCH, ST_NOTFOUND = "ok", "adjusted", "mismatch", "not_found"
_DASHES = "–—―ㅡ-_~"


def _runs(mask, min_gap=1):
    out, start, gap, end = [], None, 0, 0
    for i, v in enumerate(mask):
        if v:
            if start is None:
                start = i
            gap, end = 0, i
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                out.append((start, end))
                start = None
    if start is not None:
        out.append((start, end))
    return out


def text_only(ink, sp):
    """글자가 될 수 없는 덩어리를 지운 잉크."""
    n, lab, stats, _ = _ccs(ink, connectivity=8)
    keep = np.zeros(n, dtype=np.uint8)
    ok = (stats[:, cv2.CC_STAT_HEIGHT] <= 2.6 * sp) & (stats[:, cv2.CC_STAT_WIDTH] <= 4 * sp)
    keep[ok] = 1
    keep[0] = 0
    return keep[lab]


def flat_staves(ctx):
    """보표 목록(위에서 아래): dict(line, sn, top, bot, sp, x0, x1)."""
    groups = ctx.get("staff_groups") or {}
    if not groups:
        st = ctx.get("staves") or []
        groups = {i: [st[i * 5:(i + 1) * 5]] for i in range(len(st) // 5)}
    left = ctx.get("staff_left") or {}
    bars = ctx.get("barlines") or {}
    out = []
    for line in sorted(groups):
        for k, ys in enumerate(groups[line]):
            if len(ys) < 5:
                continue
            bx = [b for b in (bars.get(line) or []) if isinstance(b, (int, float))]
            out.append(dict(line=line, sn=k + 1, top=float(ys[0]), bot=float(ys[4]),
                            sp=(ys[4] - ys[0]) / 4.0, x0=int(left.get(line) or 0),
                            x1=int(max(bx)) if bx else None))
    return out


def _bands(work, y0, y1):
    y0, y1 = int(max(0, y0)), int(min(work.shape[0], y1))
    if y1 <= y0:
        return []
    return [(y0 + a, y0 + b) for a, b in _runs(work[y0:y1].sum(axis=1) > 0, 1)]


def _is_text_band(a, b, sp):
    return 1.0 * sp <= (b - a + 1) <= 3.5 * sp


def _segments(work, a, b, gap):
    return _runs(work[a:b + 1].sum(axis=0) > 0, min_gap=gap)


def _box(work, a, b, x0, x1):
    ys = np.where(work[a:b + 1, x0:x1 + 1].sum(axis=1) > 0)[0]
    return (x0, a + int(ys[0]), x1, a + int(ys[-1]))


def _inline(boxes):
    """줄 높이에서 벗어난 덩어리(아래 장구 줄의 '(>)' 같은 것)를 뺀다."""
    if len(boxes) < 3:
        return boxes
    cy = float(np.median([(b[1] + b[3]) / 2.0 for b in boxes]))
    hh = float(np.median([b[3] - b[1] + 1 for b in boxes]))
    return [b for b in boxes if abs((b[1] + b[3]) / 2.0 - cy) <= 0.6 * hh]


def place_lyrics(work, band, syl, sp):
    a, b = band
    base = max(2, int(0.45 * sp))
    found, status = None, ST_MISMATCH
    for gap in [base] + list(range(2, max(3, int(0.8 * sp)))):
        raw = [_box(work, a, b, x0, x1) for x0, x1 in _segments(work, a, b, gap)]
        for cand in (raw, _inline(raw)):
            if len(cand) == len(syl):
                found, status = cand, (ST_OK if gap == base else ST_ADJUSTED)
                break
        if found is not None:
            break
        if gap == base:
            first = raw
    boxes = found if found is not None else first
    label = _split_label(work, boxes, syl) if status != ST_MISMATCH else None
    if label is not None:
        boxes = [label[1]] + boxes[1:]
    if status != ST_MISMATCH:
        # 너비 확인: 붙임표가 아닌 음절 덩어리는 글자 높이의 0.25~2.6배(낱말이면 글자 수만큼)
        hgt = float(np.median([bx[3] - bx[1] + 1 for bx in boxes if True])) if boxes else 1.0
        hgt = max(hgt, 0.9 * sp)
        for bx, t in zip(boxes, syl):
            w = bx[2] - bx[0] + 1
            n = max(1, len(t.rstrip("-")))
            if t not in _DASHES and not (0.25 * hgt <= w <= max(2.6, 1.1 * n) * hgt):
                status = ST_MISMATCH
                break
    return boxes, status, (label[0] if label is not None else None)


def _split_label(work, boxes, syl):
    """[v6.14] 줄 맨 앞 덩어리에 절 번호("1.", "2.")가 붙어 있으면 떼어 낸다(몽금포타령: '2.갈'이 한 덩어리라
    너비 검사에서 떨어져 2절 첫 줄이 빠졌다). 반환: (번호 상자, 음절 상자) 또는 None."""
    if len(boxes) < 3 or not syl or syl[0] in _DASHES:
        return None
    ws = sorted(b[2] - b[0] + 1 for b, t in zip(boxes[1:], syl[1:]) if t not in _DASHES)
    if not ws:
        return None
    med = ws[len(ws) // 2]
    x0, y0, x1, y1 = boxes[0]
    if x1 - x0 + 1 < 1.5 * med:
        return None
    cols = work[y0:y1 + 1, x0:x1 + 1].sum(axis=0) > 0
    segs = _runs(cols, 1)
    best = None
    for i in range(len(segs) - 1):
        cut_l, cut_r = segs[i][1], segs[i + 1][0]
        right_w = x1 - (x0 + cut_r) + 1
        left_w = cut_l + 1
        if left_w <= 1.0 * med and 0.6 * med <= right_w <= 1.4 * med:
            gap = cut_r - cut_l
            if best is None or gap > best[0]:
                best = (gap, cut_l, cut_r)
    if best is None:
        return None
    _g, cl, cr = best
    return (_box(work, y0, y1, x0, x0 + cl), _box(work, y0, y1, x0 + cr, x1))


def _glyph_len(chord):
    return max(1, len(chord.replace("maj", "M").replace("(", "").replace(")", "")))


def place_chords(work, band, chords, sp):
    """잘게 나눈 글자 조각을 DP로 묶어 코드 개수만큼의 덩어리로. 비용 = 예상 너비와의 차 − 경계 빈칸."""
    a, b = band
    segs = _segments(work, a, b, 1)
    n, k = len(segs), len(chords)
    if n < k or k == 0:
        return [], ST_MISMATCH
    widths = [x1 - x0 + 1 for x0, x1 in segs]
    unit = sum(widths) / float(sum(_glyph_len(c) for c in chords))
    gaps = [segs[i + 1][0] - segs[i][1] for i in range(n - 1)]
    pre = [0]
    for w in widths:
        pre.append(pre[-1] + w)
    INF = float("inf")
    dp = [[INF] * (n + 1) for _ in range(k + 1)]
    back = [[0] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0
    for j in range(1, k + 1):
        expect = _glyph_len(chords[j - 1]) * unit
        for e in range(j, n - (k - j) + 1):
            for s in range(j - 1, e):
                if dp[j - 1][s] == INF:
                    continue
                cost = abs((pre[e] - pre[s]) - expect) / unit
                if s > 0:
                    cost -= 3.0 * gaps[s - 1] / unit
                if dp[j - 1][s] + cost < dp[j][e]:
                    dp[j][e], back[j][e] = dp[j - 1][s] + cost, s
    if dp[k][n] == INF:
        return [], ST_MISMATCH
    cuts, e = [], n
    for j in range(k, 0, -1):
        s = back[j][e]
        cuts.append((s, e))
        e = s
    cuts.reverse()
    boxes = [_box(work, a, b, segs[s][0], segs[e - 1][1]) for s, e in cuts]
    ok = all(0.5 <= (bx[2] - bx[0] + 1) / (_glyph_len(c) * unit) <= 1.8 for bx, c in zip(boxes, chords))
    return boxes, (ST_OK if ok else ST_MISMATCH)


def pdf_row_clean(tokens) -> bool:
    """PDF 글자 층에서 온 가사 줄이 멀쩡한가(글꼴 인코딩이 깨진 PDF는 기호·숫자투성이로 나온다 — 여정)."""
    toks = [t["text"] for t in tokens if t.get("text") and t["text"] not in "-–"]
    if len(toks) < 2:
        return False
    han = sum(1 for t in toks if all("가" <= c <= "힣" or c in ".,!?~'\"" for c in t))
    lat = [t for t in toks if all(c.isalpha() or c in "-.,!?'’" for c in t) and any(c.isalpha() for c in t)]
    if han >= 0.6 * len(toks):
        return True
    return len(lat) >= 0.8 * len(toks) and sum(len(t) for t in lat) / max(1, len(lat)) >= 2.0


def locate(gray, ctx, data, il, known_boxes=()):
    """AI 응답(data)의 가사·코드를 그림에서 찾는다.
    반환: (가사 토큰들, 코드 글자들, 줄 기록들[{line, staff, kind, status, n_found, n_ai, texts, band}])."""
    ink = (gray < 160).astype(np.uint8)
    for (x0, y0, x1, y1) in known_boxes:                      # 이미 아는 셈여림 글자(p, mf …)는 가사·코드가 아니다
        ink[int(max(0, y0)):int(y1) + 1, int(max(0, x0)):int(x1) + 1] = 0
    H, W = ink.shape
    staves = flat_staves(ctx)
    if not staves:
        return [], [], []
    sp_all = float(np.median([s["sp"] for s in staves]))
    txt = text_only(ink, sp_all)
    # AI 응답을 보표 순서로 편다. 줄(시스템) 수·보표 수가 다르면 맞는 줄만 쓴다.
    by_line = {}
    lines = sorted({s["line"] for s in staves})
    systems = sorted((s for s in (data.get("systems") or []) if isinstance(s, dict)),
                     key=lambda s: s.get("index") or 0)
    for li, sysd in zip(lines, systems):
        by_line[li] = [d if isinstance(d, dict) else {} for d in (sysd.get("staves") or [])]
    tokens, chord_items, rows = [], [], []
    prev_text_bot = 0
    for i, st in enumerate(staves):
        sp = st["sp"]
        x1 = st["x1"] if st["x1"] else W - 1
        work = np.zeros_like(ink)
        work[:, st["x0"] + 5:x1 - 5] = txt[:, st["x0"] + 5:x1 - 5]
        n_st = sum(1 for s in staves if s["line"] == st["line"])
        dl = by_line.get(st["line"]) or []
        d = dl[st["sn"] - 1] if (len(dl) == n_st and st["sn"] - 1 < len(dl)) else {}
        nxt_top = staves[i + 1]["top"] if i + 1 < len(staves) else min(H, st["bot"] + 12 * sp)
        # ---- 가사(여러 절): 보표 아래 글자 줄들 가운데, AI 절 수만큼 이어진 묶음으로 가장 잘 맞는 것
        verses = [[str(t) for t in v if str(t).strip()] for v in (d.get("lyrics") or []) if isinstance(v, list)]
        verses = [v for v in verses if v]
        lyr_bot = st["bot"]
        if verses:
            bands = [(a, b) for a, b in _bands(work, st["bot"] + 1, nxt_top)
                     if a - st["bot"] > 1.0 * sp and _is_text_band(a, b, sp)]
            best = None
            for s0 in range(0, max(1, len(bands) - len(verses) + 1)):
                res = []
                for vi, syl in enumerate(verses):
                    if s0 + vi >= len(bands):
                        res.append((None, [], ST_NOTFOUND, None))
                        continue
                    boxes, stt, lab = place_lyrics(work, bands[s0 + vi], syl, sp)
                    res.append((bands[s0 + vi], boxes, stt, lab))
                score_ = sum(1 for r in res if r[2] in (ST_OK, ST_ADJUSTED))
                if best is None or score_ > best[0]:
                    best = (score_, res)
            labels = [str(t).strip() for t in (d.get("verse_labels") or []) if str(t).strip()]
            for vi, (band, boxes, stt, lab) in enumerate(best[1]):
                syl = verses[vi]
                rows.append(dict(line=st["line"], staff=st["sn"], kind="lyrics", row=vi, status=stt,
                                 n_found=len(boxes), n_ai=len(syl), texts=syl, band=band))
                if band is not None:
                    lyr_bot = max(lyr_bot, band[1])
                if stt not in (ST_OK, ST_ADJUSTED):
                    continue
                full = [bx for bx, t in zip(boxes, syl) if t not in _DASHES] or boxes
                y_a, y_b = float(np.median([bx[1] for bx in full])), float(np.median([bx[3] for bx in full]))
                cy, h = (y_a + y_b) / 2.0, y_b - y_a + 1
                for k_, ((bx0, by0, bx1, by1), t) in enumerate(zip(boxes, syl)):
                    if k_ == 0 and lab is not None:
                        # 절 번호: PDF 글자 경로와 같이 '1.장' 한 토큰으로(원본과 같은 자리·모양으로 그려진다)
                        num = labels[vi] if vi < len(labels) else f"{vi + 1}."
                        t, bx0 = num + t, min(bx0, lab[0])
                    tk = {"text": t, "x": (bx0 + bx1) / 2.0, "y": cy, "h": h,
                          "line": st["line"], "staff": st["sn"], "row": vi, "src": "ai"}
                    if t in _DASHES:
                        tk.update(text="-", hdy=(by0 + by1) / 2.0 - cy, hw=float(bx1 - bx0 + 1))
                    tokens.append(tk)
        # ---- 코드: 보표 위 가장 가까운 글자 줄
        chords = [str(c).strip() for c in (d.get("chords") or []) if str(c).strip()]
        if chords:
            cw = work.copy()
            cw[:, :st["x0"] + int(2.5 * sp)] = 0               # 음자리표 위 마디 번호
            upper = max(prev_text_bot + 1, st["top"] - 7 * sp)
            band = None
            for a, b in reversed(_bands(cw, upper, st["top"] - 1)):
                if st["top"] - b > 0.6 * sp and _is_text_band(a, b, sp):
                    band = (a, b)
                    break
            if band is None:
                rows.append(dict(line=st["line"], staff=st["sn"], kind="chords", row=0, status=ST_NOTFOUND,
                                 n_found=0, n_ai=len(chords), texts=chords, band=None))
            else:
                boxes, stt = place_chords(cw, band, chords, sp)
                rows.append(dict(line=st["line"], staff=st["sn"], kind="chords", row=0, status=stt,
                                 n_found=len(boxes), n_ai=len(chords), texts=chords, band=band))
                if stt == ST_OK:
                    cy = (band[0] + band[1]) / 2.0
                    for (bx0, _y0, bx1, _y1), t in zip(boxes, chords):
                        chord_items.append({"text": t, "x0": float(bx0), "x1": float(bx1), "y": cy,
                                            "h": float(band[1] - band[0] + 1), "src": "ai"})
        prev_text_bot = int(lyr_bot)
    return tokens, chord_items, rows


def page_images(gray, ctx, max_side=1568):
    """AI에 보낼 그림들(PNG 바이트): 쪽 전체 1장 + 줄(시스템) 띠들. 그리고 줄마다 보표 수."""
    staves = flat_staves(ctx)
    H, W = gray.shape[:2]

    def enc(g):
        h, w = g.shape[:2]
        k = max_side / float(max(h, w))
        if k < 1.0:
            g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", g)
        return buf.tobytes() if ok else b""
    imgs = [enc(gray)]
    counts = []
    lines = sorted({s["line"] for s in staves})
    for n, li in enumerate(lines):
        ss = [s for s in staves if s["line"] == li]
        sp = ss[0]["sp"]
        prev = [s for s in staves if s["line"] == lines[n - 1]] if n > 0 else []
        nxt = [s for s in staves if s["line"] == lines[n + 1]] if n + 1 < len(lines) else []
        y0 = max(0, ss[0]["top"] - 7 * sp, (prev[-1]["bot"] + 3 * sp) if prev else 0)
        y1 = min(H, ss[-1]["bot"] + 12 * sp, (nxt[0]["top"] - 2 * sp) if nxt else H)
        if y1 - y0 < 4 * sp:
            y0, y1 = max(0, ss[0]["top"] - 4 * sp), min(H, ss[-1]["bot"] + 8 * sp)
        imgs.append(enc(gray[int(y0):int(y1)]))
        counts.append(len(ss))
    return imgs, counts


def lyric_bands(gray, ctx):
    """[v6.20] 그림에서 찾은 '가사 줄' 상자들 [(x0, y0, x1, y1)] — 글자층이 없어도(그림 가사·스캔) 쓴다.
    보표 아래, 오선에서 1칸 넘게 떨어진 글자 높이(1~3.5칸)의 줄 가운데 글자 같은 덩어리가 3개 이상인 줄.
    주황 점선(인식 못 한 잉크)에서 가사를 빼는 데 쓴다 — 글자는 AI 글자 읽기·가사 입력이 맡는다."""
    ink = (gray < 160).astype(np.uint8)
    H, W = ink.shape
    staves = flat_staves(ctx)
    if not staves:
        return []
    sp_all = float(np.median([s["sp"] for s in staves]))
    txt = text_only(ink, sp_all)
    out = []
    for i, st in enumerate(staves):
        sp = st["sp"]
        x1 = st["x1"] if st["x1"] else W - 1
        x0 = max(0, st["x0"])
        nxt_top = staves[i + 1]["top"] - 0.3 * sp if i + 1 < len(staves) else min(H, st["bot"] + 12 * sp)
        work = txt[:, x0:x1]
        for a, b in _bands(work, st["bot"] + 1, nxt_top):
            if a - st["bot"] <= 1.0 * sp or not _is_text_band(a, b, sp):
                continue
            # 글자 줄 판정 — 글자 덩어리(세로 틈으로 묶음, 폭 0.3~2.6칸) 4개 이상이 촘촘히(평균 간격 10칸 이하) 늘어선 줄.
            # 띄엄띄엄한 코드 이름 줄(D G mp C …)이나 음표 위 점·도돌이 번호는 가사 줄이 아니다(사냥꾼의 합창·황금별).
            band = work[a:b + 1]
            cols = band.sum(axis=0) > 0
            segs = [(p, q) for p, q in _runs(cols, max(2, int(0.25 * sp)))]
            glyphs, n_ch = [], 0
            for p, q in segs:
                # 글자 하나(0.3~2.6칸) 또는 띄어 쓰지 않은 낱말(최대 10칸 — 사랑해의 발음 줄 '운트이히')
                if not (0.3 * sp <= q - p + 1 <= 10 * sp):
                    continue
                ys_ = np.where(band[:, p:q + 1].sum(axis=1) > 0)[0]
                if len(ys_) and (ys_[-1] - ys_[0] + 1) >= 0.6 * sp:
                    hh = ys_[-1] - ys_[0] + 1
                    glyphs.append((p, q, int(ys_[0]), int(ys_[-1])))
                    n_ch += max(1, int(round((q - p + 1) / max(1.0, 0.9 * hh))))
            if n_ch < 4 or len(glyphs) < 2:
                continue
            span = glyphs[-1][1] - glyphs[0][0]
            if span / float(max(1, n_ch - 1)) > 10 * sp:
                continue
            # 줄 전체가 아니라 글자 덩어리 자리만(글자 사이의 기호는 남긴다)
            for p, q, y0_, y1_ in glyphs:
                out.append((float(x0 + p - 0.3 * sp), float(a + y0_ - 0.3 * sp),
                            float(x0 + q + 0.3 * sp), float(a + y1_ + 0.3 * sp)))
    return out
