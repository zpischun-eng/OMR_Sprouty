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


def _is_dash_box(bx, hgt):
    """붙임표(–, —) 모양: 낮고 가로로 긴 덩어리."""
    w, h = bx[2] - bx[0] + 1, bx[3] - bx[1] + 1
    return h <= 0.35 * hgt and w >= 1.6 * h


def _align(boxes, syl, hgt):
    """[v6.51] 덩어리 ↔ 음절 짝짓기(순서 유지 DP). 개수가 같아도 '우연히 맞은' 경우를 걸러 낸다(그리운 금강산:
    절 번호 '1.'이 덩어리 하나로 세어지고 '런--가'의 붙임표 수가 AI와 달라, 개수만 맞고 한 칸씩 밀렸다).
      · 붙임표 음절은 붙임표 모양 덩어리하고만, 글자 음절은 글자 덩어리하고만 짝짓는다.
      · 남는 덩어리는 건너뛸 수 있다 — 줄 맨 앞의 좁은 덩어리(절 번호·점)는 싸게, 나머지는 비싸게.
      · 붙임표 음절은 짝 없이 넘어갈 수 있다(인쇄된 붙임표 수가 다름). 글자 음절은 반드시 짝이 있어야 한다.
    반환: (음절별 덩어리 번호 또는 None, 건너뛴 덩어리 번호들, 평균 비용) 또는 None(짝지을 수 없음)."""
    import math
    nb, ns = len(boxes), len(syl)
    INF = 1e9
    dash_b = [_is_dash_box(bx, hgt) for bx in boxes]
    dash_s = [t in _DASHES for t in syl]
    first_text = next((k for k in range(nb) if not dash_b[k]), 0)

    def m_cost(i, j):
        if dash_s[j] != dash_b[i]:
            return INF
        if dash_s[j]:
            return 0.0
        w = boxes[i][2] - boxes[i][0] + 1
        n = max(1, len(syl[j].rstrip("-")))
        r = w / (0.95 * hgt * n)
        return min(2.0, abs(math.log(max(r, 1e-3)))) * 0.5

    def skip_b(i, j):
        w = boxes[i][2] - boxes[i][0] + 1
        if j == 0 and w <= 0.75 * hgt:        # 줄 맨 앞(아직 음절을 하나도 안 씀)의 좁은 덩어리 = 절 번호·점
            return 0.05
        if w <= 0.25 * hgt:                    # 잡티
            return 0.2
        return 1.5

    D = [[INF] * (ns + 1) for _ in range(nb + 1)]
    P = [[None] * (ns + 1) for _ in range(nb + 1)]
    D[0][0] = 0.0
    for i in range(nb + 1):
        for j in range(ns + 1):
            c = D[i][j]
            if c >= INF:
                continue
            if i < nb and j < ns:
                mc = m_cost(i, j)
                if c + mc < D[i + 1][j + 1]:
                    D[i + 1][j + 1], P[i + 1][j + 1] = c + mc, ("m", i, j)
            if i < nb:
                sc = skip_b(i, j)
                if c + sc < D[i + 1][j]:
                    D[i + 1][j], P[i + 1][j] = c + sc, ("sb", i, j)
            if j < ns and dash_s[j]:
                if c + 0.2 < D[i][j + 1]:
                    D[i][j + 1], P[i][j + 1] = c + 0.2, ("ss", i, j)
    if D[nb][ns] >= INF:
        return None
    assign, skipped = [None] * ns, []
    i, j = nb, ns
    while (i, j) != (0, 0):
        op, pi, pj = P[i][j]
        if op == "m":
            assign[pj] = pi
        elif op == "sb":
            skipped.append(pi)
        i, j = (pi, pj) if op != "m" else (pi, pj)
    _ = first_text
    return assign, sorted(skipped), D[nb][ns] / max(1, ns)


def place_lyrics(work, band, syl, sp, expect_label=False):
    """[v6.51] 틈 기준을 바꿔 가며 덩어리를 나누고, 각 기준에서 DP로 음절과 짝지어 가장 잘 맞는 것을 쓴다.
    반환: (음절별 상자, 상태, 절 번호 상자 또는 None)."""
    a, b = band
    base = max(2, int(0.45 * sp))
    best = None                                # (점수, 상자들, 상태, 번호 상자)
    for gap in [base] + list(range(2, max(3, int(0.8 * sp)))):
        raw = [_box(work, a, b, x0, x1) for x0, x1 in _segments(work, a, b, gap)]
        for cand in (raw, _inline(raw)):
            if not cand:
                continue
            lab0 = _split_label(work, cand, syl)          # '2.갈'처럼 번호가 첫 음절에 붙은 덩어리
            if lab0 is not None:
                cand = [lab0[0], lab0[1]] + cand[1:]
            full = [bx for bx in cand if bx[3] - bx[1] + 1 >= 0.5 * sp]
            hgt = max(float(np.median([bx[3] - bx[1] + 1 for bx in full])) if full else sp, 0.9 * sp)
            al = _align(cand, syl, hgt)
            if al is None:
                continue
            assign, skipped, avg = al
            n_dash_miss = sum(1 for k, t in enumerate(syl) if assign[k] is None)
            lead = [k for k in skipped if k < min([q for q in assign if q is not None] or [0])]
            other_skip = [k for k in skipped if k not in lead]
            bad = len(other_skip) + 0.5 * n_dash_miss
            score_ = avg + 0.3 * bad + (0.0 if gap == base else 0.05)
            if best is None or score_ < best[0]:
                # 상자: 짝 없는 붙임표 음절은 앞뒤 상자 사이에 둔다
                out = []
                for k, t in enumerate(syl):
                    if assign[k] is not None:
                        out.append(cand[assign[k]])
                    else:
                        prv = next((cand[assign[q]] for q in range(k - 1, -1, -1) if assign[q] is not None), None)
                        nxt = next((cand[assign[q]] for q in range(k + 1, len(syl)) if assign[q] is not None), None)
                        xa = prv[2] if prv else (nxt[0] - sp if nxt else a)
                        xb = nxt[0] if nxt else xa + sp
                        cy_ = (prv or nxt or (0, a, 0, b))
                        my = (cy_[1] + cy_[3]) // 2
                        out.append((int(xa + 1), int(my), int(max(xa + 2, xb - 1)), int(my)))
                lab_box = None
                if lead:
                    lb = [cand[k] for k in lead]
                    lab_box = (min(q[0] for q in lb), min(q[1] for q in lb), max(q[2] for q in lb), max(q[3] for q in lb))
                ok_exact = (not skipped or (lead and not other_skip)) and n_dash_miss == 0 and avg < 0.35
                if avg >= 0.7 or len(other_skip) > max(1, len(syl) // 8) or n_dash_miss > max(2, len(syl) // 6):
                    stt = ST_MISMATCH
                elif ok_exact and gap == base:
                    stt = ST_OK
                else:
                    stt = ST_ADJUSTED
                if lab_box is not None and not expect_label and lab0 is None \
                        and (lab_box[3] - lab_box[1] + 1) < 0.55 * hgt:
                    lab_box = None                  # 번호라고 듣지 못했고 낮은 덩어리(점·잡티)면 번호로 쓰지 않는다
                best = (score_, out, stt, lab_box)
    if best is None:
        raw = [_box(work, a, b, x0, x1) for x0, x1 in _segments(work, a, b, base)]
        return raw, ST_MISMATCH, None
    _sc, boxes, stt, lab_box = best
    return boxes, stt, lab_box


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
    """[v6.74] 그대로 맞춰 보고, 안 맞으면 글자 줄에 섞인 숨표(,) 같은 작은 조각을 빼고 다시 맞춘다
    (천 개의 바람이 되어 1·5번째 줄: 줄 끝 숨표 때문에 코드 8개가 통째로 빠짐)."""
    boxes, stt = _place_chords(work, band, chords, sp, False)
    if stt != ST_OK:
        b2, s2 = _place_chords(work, band, chords, sp, True)
        if s2 == ST_OK:
            return b2, s2
    return boxes, stt


def _drop_lone_commas(work, y0, y1, sp):
    """[v6.74] 보표 위 글자 자리에서 혼자 떨어진 작은 덩어리(숨표 ',' — 높이 1.3칸·너비 0.8칸 이하, 옆 0.6칸 안에
    다른 글자가 없음)를 지운다. 코드 글자의 'm'·'7'·'♭'은 옆 글자에 붙어 있어 남는다.
    숨표가 코드 줄과 세로로 겹치면 글자 줄을 못 찾거나(줄이 두꺼워짐·오선 쪽과 이어짐) 코드 수가 안 맞았다."""
    if y1 - y0 < 3:
        return
    sub = work[y0:y1]
    n, lab, stats, _ = _ccs((sub > 0).astype(np.uint8), connectivity=8)
    boxes = [(stats[j, cv2.CC_STAT_LEFT], stats[j, cv2.CC_STAT_TOP], stats[j, cv2.CC_STAT_WIDTH],
              stats[j, cv2.CC_STAT_HEIGHT]) for j in range(1, n)]
    for j, (x, y, w, h) in enumerate(boxes, start=1):
        if not (0.35 * sp <= h <= 1.3 * sp and 0.15 * sp <= w <= 0.8 * sp):
            continue
        lone = True
        for k, (x2, y2, w2, h2) in enumerate(boxes, start=1):
            if k == j or y2 + h2 <= y or y2 >= y + h:
                continue
            gap = max(x2 - (x + w), x - (x2 + w2))
            if gap <= 0.6 * sp:
                lone = False
                break
        if lone:
            sub[lab == j] = 0


def _place_chords(work, band, chords, sp, drop_small):
    """잘게 나눈 글자 조각을 DP로 묶어 코드 개수만큼의 덩어리로. 비용 = 예상 너비와의 차 − 경계 빈칸."""
    a, b = band
    segs = _segments(work, a, b, 1)
    if drop_small and segs:
        hs = []
        for x0, x1 in segs:
            bx = _box(work, a, b, x0, x1)
            hs.append(bx[3] - bx[1] + 1)
        hm = float(np.median(hs))
        segs = [sg for sg, h in zip(segs, hs) if not (h < 0.62 * hm and (sg[1] - sg[0] + 1) < 0.5 * hm)]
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
    # [v7.22] 코드 사이·앞뒤에 낀 다른 글자(셈여림 mp·f 등 — 보리밭: 줄마다 첫 코드 앞 'mp'·'f'가 같은 글자 줄에 있어
    # 첫 코드와 한 덩어리로 묶여 줄 전체가 '자리를 못 찾음'이 됨)는 건너뛸 수 있게 한다. 건너뛴 조각은 back에 -1-s로 적는다.
    SKIP = 4.0
    for j in range(0, k + 1):
        expect = _glyph_len(chords[j - 1]) * unit if j > 0 else 0.0
        for e in range(j, n + 1):
            if j > 0:
                for s in range(j - 1, e):
                    if dp[j - 1][s] == INF:
                        continue
                    span_ = segs[e - 1][1] - segs[s][0] + 1
                    if not (0.5 <= span_ / max(1e-6, expect) <= 1.8):
                        continue                    # 아래 맞춤 검사에 어차피 떨어질 묶음 — 대신 건너뛰기로
                    cost = abs((pre[e] - pre[s]) - expect) / unit
                    if s > 0:
                        cost -= 3.0 * gaps[s - 1] / unit
                    if dp[j - 1][s] + cost < dp[j][e]:
                        dp[j][e], back[j][e] = dp[j - 1][s] + cost, s
            if e > 0 and dp[j][e - 1] != INF:
                # 조각 e-1을 어느 코드에도 넣지 않는다(코드 경계에서만)
                c_ = dp[j][e - 1] + SKIP + 0.5 * widths[e - 1] / unit
                if c_ < dp[j][e]:
                    dp[j][e], back[j][e] = c_, -1 - (e - 1)
    if dp[k][n] == INF:
        return [], ST_MISMATCH
    cuts, e, j = [], n, k
    while e > 0 and j >= 0:
        s = back[j][e]
        if s < 0:                                   # 건너뛴 조각
            e -= 1
            continue
        if j == 0:
            break
        cuts.append((s, e))
        e = s
        j -= 1
    if len(cuts) != k:
        return [], ST_MISMATCH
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
    ink_raw = ink.copy()
    for (x0, y0, x1, y1) in known_boxes:                      # 이미 아는 셈여림 글자(p, mf …)는 가사·코드가 아니다
        ink[int(max(0, y0)):int(y1) + 1, int(max(0, x0)):int(x1) + 1] = 0
    H, W = ink.shape
    staves = flat_staves(ctx)
    if not staves:
        return [], [], []
    sp_all = float(np.median([s["sp"] for s in staves]))
    txt = text_only(ink, sp_all)
    # [v7.22] 코드 자리는 셈여림 상자를 지우지 않은 그림으로 찾는다 — Audiveris 셈여림 상자가 옆 코드 글자까지 덮는 일이
    # 있다(보리밭 3·5번째 줄: 'f' 상자가 'B♭'의 B까지 덮어 코드가 한 칸씩 밀림). 코드 사이에 낀 셈여림은 건너뛴다.
    txt_ch = text_only(ink_raw, sp_all) if known_boxes else txt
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
                    exp_lab = bool([t for t in (d.get("verse_labels") or []) if str(t).strip()])
                    boxes, stt, lab = place_lyrics(work, bands[s0 + vi], syl, sp, exp_lab)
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
                    if t in _DASHES and by1 <= by0 and (ink[max(0, by0 - 1):by0 + 2, bx0:bx1 + 1] > 0).any(axis=0).mean() < 0.6:
                        continue            # [v10.1] AI만 읽었고 인쇄되지 않은 붙임표 — 앞뒤 글자 사이를 통째로 긋던 것(음악사 73마디)
                    if t in _DASHES:
                        tk.update(text="-", hdy=(by0 + by1) / 2.0 - cy, hw=float(bx1 - bx0 + 1))
                    tokens.append(tk)
        # ---- 코드: 보표 위 가장 가까운 글자 줄
        chords = [str(c).strip() for c in (d.get("chords") or []) if str(c).strip()]
        if chords:
            cw = np.zeros_like(ink)
            cw[:, st["x0"] + 5:x1 - 5] = txt_ch[:, st["x0"] + 5:x1 - 5]
            cw[:, :st["x0"] + int(2.5 * sp)] = 0               # 음자리표 위 마디 번호
            upper = max(prev_text_bot + 1, st["top"] - 7 * sp)
            _drop_lone_commas(cw, int(max(0, upper)), int(st["top"]), sp)      # [v6.74] 숨표(,)
            # [v8.20] 후보 글자 줄들을 가까운 순서로 모아, 코드 수와 맞게 놓이는 첫 줄을 쓴다.
            # 보표에 가장 가까운 글자 덩어리가 셋잇단 3·셈여림·꺾쇠·기둥과 위아래로 붙어 두꺼우면, 더 위의 줄(빠르기말
            # 'Tempo rubato'·작사/작곡 줄)로 가지 말고 그 덩어리를 가로 잉크 양으로 끊어 코드 줄을 찾는다
            # (첫눈 오는 날 만나자·하얀 겨울로 간다 첫 줄: 코드가 제목 줄에 붙었다).
            cands = []

            def _split(a, b):
                prof = cw[a:b + 1].sum(axis=1).astype(float)
                out_ = []
                if prof.max() > 0:
                    for frac in (0.25, 0.15, 0.08, 0.04):
                        for p0, p1 in reversed(_runs(prof > frac * prof.max(), 1)):
                            a2, b2 = a + p0, a + p1
                            if st["top"] - b2 > 0.6 * sp and _is_text_band(a2, b2, sp) and (a2, b2) not in out_:
                                out_.append((a2, b2))
                return out_
            near_regs = [(a, b) for a, b in reversed(_bands(cw, upper, st["top"] - 1)) if st["top"] - b < 5.5 * sp]
            for a, b in near_regs[:1]:
                if st["top"] - b > 0.6 * sp and _is_text_band(a, b, sp):
                    cands.append((a, b))
                elif b - a + 1 > 1.5 * sp:
                    cands += _split(a, b)
            for a, b in reversed(_bands(cw, upper, st["top"] - 1)):
                if st["top"] - b > 0.6 * sp and _is_text_band(a, b, sp) and (a, b) not in cands:
                    cands.append((a, b))
            # [v7.22] 셈여림(f의 꼬리)·셋잇단 숫자·rit. 같은 글자가 코드 줄과 위아래로 이어진 경우(보리밭 2~5번째 줄)
            ya_, yb_ = int(max(0, upper)), int(st["top"] - 1)
            if yb_ > ya_:
                for c_ in _split(ya_, yb_):
                    if c_ not in cands:
                        cands.append(c_)
            band, boxes, stt = None, [], ST_NOTFOUND
            for c_ in cands:
                bx_, st_ = place_chords(cw, c_, chords, sp)
                if band is None or st_ == ST_OK:
                    band, boxes, stt = c_, bx_, st_
                if st_ == ST_OK:
                    break
            if band is None:
                rows.append(dict(line=st["line"], staff=st["sn"], kind="chords", row=0, status=ST_NOTFOUND,
                                 n_found=0, n_ai=len(chords), texts=chords, band=None))
            else:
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
