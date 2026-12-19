# omr_bridge/dheads.py
# ---------------------------------------------------------------------------
# [v6.83] 마름모 음표 머리(노래로 배우는 음악사의 리듬 성부 — 꽉 찬 마름모 = 4분·8분, 속 빈 마름모 = 2분)
#
# Audiveris는 보통 오선(5선)에서는 타원 머리만 찾는다. 마름모 머리는 '5선 무음정 타악기 오선(drumNotation)'에서만
# 찾아서, 이 악보에서는 꽉 찬 마름모의 일부만 검은 머리로 (음높이도 어긋나게) 읽고, 속 빈 마름모는 아예 못 읽었다.
# X 머리(xheads.py)와 같은 방법을 쓴다: 인식에 넣기 '전에' 마름모를 찾아 인식용 사본에서만 타원 머리로 칠하고
# (꽉 찬 것 → 검은 타원, 속 빈 것 → 빈 타원), 편집 모델을 만든 뒤 같은 자리 음표에 head="diamond"를 붙인다.
#
# 찾는 법: 마름모 본(꽉 참·속 빔)과 타원 본을 함께 맞춰 보아 마름모 쪽이 뚜렷이 더 닮은 곳만.
#   · 상자 네 모서리는 빈칸(꼭짓점이 뾰족), 키 ≈ 폭, 위·아래 1/4 높이의 폭이 가운데 폭의 3/4 이하
#   · 꽉 찬 것은 가운데가 잉크(올림표 안쪽 칸 탈락), 속 빈 것은 가운데가 비고 네 꼭짓점에 잉크(X 머리 탈락)
#   · 오선 근처(위·아래 4.5칸 안)이고 기둥이 꼭짓점에 붙어 있다(기둥 없는 것은 기둥 있는 마름모 옆 2도 머리만)
# ---------------------------------------------------------------------------
import cv2
import numpy as np

from omr_bridge import xheads


def tmpl(w, h, kind, th):
    t = np.zeros((h, w), np.float32)
    pts = np.array([[w//2, 0], [w-1, h//2], [w//2, h-1], [0, h//2]], np.int32)
    if kind == 'df': cv2.fillPoly(t, [pts], 1.0)
    elif kind == 'dv': cv2.polylines(t, [pts], True, 1.0, th)
    elif kind == 'ef': cv2.ellipse(t, (w//2, h//2), (w//2-1, int(h*0.38)), -20, 0, 360, 1.0, -1)
    elif kind == 'ev': cv2.ellipse(t, (w//2, h//2), (w//2-1, int(h*0.38)), -20, 0, 360, 1.0, th)
    return t



def staves(bw, il):
    """오선 묶음 [(y0..y4)] — 가로로 긴 줄 다섯."""
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(il*6), 1)))
    rows = np.where(lines.sum(axis=1) > bw.shape[1]*0.25)[0]
    ys = []
    for r in rows:
        if not ys or r - ys[-1][-1] > 2: ys.append([r])
        else: ys[-1].append(r)
    cs = [float(np.mean(g)) for g in ys]
    out = []; i = 0
    while i + 4 < len(cs):
        d = np.diff(cs[i:i+5])
        if all(abs(x - il) < il*0.25 for x in d): out.append(cs[i:i+5]); i += 5
        else: i += 1
    return out



_MEMO = []          # [v7.11] [(열쇠, 결과)] — 한 페이지에 세 번(캐시 열쇠 두 번 + 표시) 부르므로 같은 그림이면 다시 쓴다


def find_diamond_heads(gray):
    """회색 그림 → ([[점수, cx, cy, w, kind('df'|'dv'), _, 기둥x]], il). 같은 그림이면 지난 결과를 다시 쓴다."""
    import hashlib
    key = (gray.shape, hashlib.blake2b(np.ascontiguousarray(gray[::3, ::3]).tobytes(), digest_size=16).digest())
    for k, v in _MEMO:
        if k == key:
            return [list(a) for a in v[0]], v[1]
    res = _find_diamond_heads(gray)
    _MEMO.append((key, res))
    del _MEMO[:-4]
    return [list(a) for a in res[0]], res[1]


def _bands(st, il, H, pad):
    """오선마다 위아래 pad 띠를 겹치면 합쳐 [(ya, yb)]로."""
    out = []
    for ys_ in sorted(st, key=lambda q: q[0]):
        a, b = max(0, int(ys_[0] - pad)), min(H, int(ys_[4] + pad) + 1)
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _find_diamond_heads(gray):
    bw = (gray < 160).astype(np.uint8)
    lt, il = xheads.staff_metrics(bw)
    if il < 8 or il > 120:
        return [], il
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(il*1.6)), 1)))
    nol = bw & (1 - lines)
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(il*1.6))))
    st = staves(bw, il)
    th = max(2, lt+1)
    H, W = bw.shape
    src = {'df': bw.astype(np.float32), 'dv': nol.astype(np.float32)}
    # [v7.11] 본 맞추기는 오선 둘레 띠에서만(마름모는 오선 위아래 4.5칸 안에서만 받는다 — 제목·가사 자리는 볼 필요 없음).
    # 띠 가장자리 여유 2칸은 본 크기(타원 본 1.3배 폭)만큼 — 띠 안 결과는 페이지 전체에서 맞춘 것과 같다
    bands = _bands(st, il, H, 6.5 * il)
    cand = []
    for kind, alt in (('df', 'ef'), ('dv', 'ev')):
        for sc in (0.95, 1.05, 1.15, 1.3):
            w = max(7, int(round(il*sc)))
            t_main, t_alt = tmpl(w, w, kind, th), tmpl(int(w*1.3), int(w*0.9), alt, th)
            for ya, yb in bands:
                sub = src[kind][ya:yb]
                if sub.shape[0] < t_alt.shape[0] + 1 or sub.shape[0] < w + 1:
                    continue
                r = cv2.matchTemplate(sub, t_main, cv2.TM_CCOEFF_NORMED)
                ra = cv2.matchTemplate(sub, t_alt, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(r > 0.6)
                for y, x in zip(ys, xs):
                    cx, cy = x + w/2.0, y + w/2.0
                    ax, ay = int(cx - w*0.65), int(cy - w*0.45)
                    sa = float(ra[ay, ax]) if 0 <= ay < ra.shape[0] and 0 <= ax < ra.shape[1] else 0.0
                    if r[y, x] < sa + 0.12: continue
                    cand.append((float(r[y, x]), cx, cy + ya, w, kind, sa))
    cand.sort(reverse=True)
    acc = []
    for s, cx, cy, w, kind, sa in cand:
        if any(abs(cx-o[1]) < il*(0.7 if kind=='df' else 0.45) and abs(cy-o[2]) < il*(0.7 if kind=='df' else 0.45) for o in acc): continue
        if not any(ys_[0] - 4.5*il <= cy <= ys_[4] + 4.5*il for ys_ in st): continue
        # 꼭짓점(위·아래·왼쪽·오른쪽)이 뾰족: 상자 네 모서리 칸은 비어 있다
        x0, y0 = int(cx - w/2), int(cy - w/2)
        if x0 < 0 or y0 < 0 or x0 + w > W or y0 + w > H: continue
        box = nol[y0:y0+w, x0:x0+w]
        q = max(2, w//5)
        if max(box[:q,:q].mean(), box[:q,-q:].mean(), box[-q:,:q].mean(), box[-q:,-q:].mean()) > 0.25: continue
        # 모양 재기: 기둥·오선을 뺀 덩어리의 키/폭(마름모 ≈ 1, 타원 ≈ 0.75)과 위아래 1/4 높이의 폭(마름모 ≈ 절반)
        bb = (bw[y0:y0+w, x0:x0+w] & (1 - vert[y0:y0+w, x0:x0+w]) & (1 - lines[y0:y0+w, x0:x0+w])).astype(np.uint8)
        bb = cv2.morphologyEx(bb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * lt + 3)))   # 오선·덧줄 자리 메우기
        if kind == 'df':
            c = w // 2
            if bb[c-1:c+2, c-1:c+2].mean() < 0.7: continue          # 가운데가 비면 올림표 안쪽 등
            rows_ = np.where(bb.sum(axis=1) > 0)[0]; cols_ = np.where(bb.sum(axis=0) > 0)[0]
            if len(rows_) < 3 or len(cols_) < 3: continue
            hh, ww = rows_[-1] - rows_[0] + 1, cols_[-1] - cols_[0] + 1
            if hh < 0.78 * ww: continue
            ymid = (rows_[0] + rows_[-1]) // 2
            wm = bb[ymid].sum()
            q1 = bb[int(rows_[0] + 0.25 * hh)].sum(); q3 = bb[int(rows_[0] + 0.75 * hh)].sum()
            if wm <= 0 or max(q1, q3) > 0.75 * wm: continue
        if kind == 'dv':
            c = w // 2; q_ = max(1, w // 6)
            if nol[y0+c-q_:y0+c+q_+1, x0+c-q_:x0+c+q_+1].mean() > 0.3: continue   # 가운데가 차면 X 머리
            # 네 꼭짓점(위·아래·왼쪽·오른쪽 가운데)에 잉크가 있어야 한다 — X 머리는 거기가 비어 있다
            tips = (bb[:q_+2, c-q_:c+q_+1].mean(), bb[-q_-2:, c-q_:c+q_+1].mean(),
                    bb[c-q_:c+q_+1, :q_+2].mean(), bb[c-q_:c+q_+1, -q_-2:].mean())
            if min(tips) < 0.12: continue
        # 기둥: 왼쪽·오른쪽 꼭짓점에서 위나 아래로
        stem = None
        for sx in list(range(x0-2, x0+3)) + list(range(x0+w-3, x0+w+2)):
            if not 0 <= sx < W: continue
            up = vert[max(0, int(cy - 2.5*il)):int(cy), sx].mean()
            dn = vert[int(cy):min(H, int(cy + 2.5*il)), sx].mean()
            if up > 0.8 or dn > 0.8: stem = sx; break
        acc.append([s, cx, cy, w, kind, sa, stem])
    # 기둥 없는 것은 기둥 있는 마름모에 붙어 있을 때만(2도 화음의 옆 머리)
    out = [a for a in acc if a[6] is not None]
    for a in acc:
        if a[6] is None and any(abs(a[1]-b[1]) < 1.3*il and abs(a[2]-b[2]) < 1.3*il and b[4] == a[4] for b in out):
            out.append(a)
    return out, il



def paint_heads(gray, ds, il):
    """인식용 사본: 마름모 자리를 지우고 타원 머리(꽉 찬 것 → 검은 타원, 속 빈 것 → 빈 타원)를 그린다. 오선·덧줄·기둥은 남긴다."""
    if not ds:
        return gray
    out = gray.copy()
    bw = (gray < 160).astype(np.uint8)
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(il * 1.3)), 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(il * 1.6))))
    lt = xheads.staff_metrics(bw)[0]
    for d in ds:
        cx, cy, w, kind = d[1], d[2], d[3], d[4]
        mg = max(1, int(round(il * 0.12)))
        x0, y0 = max(0, int(cx - w / 2) - mg), max(0, int(cy - w / 2) - mg)
        x1, y1 = min(out.shape[1], int(cx + w / 2) + mg + 1), min(out.shape[0], int(cy + w / 2) + mg + 1)
        sub = out[y0:y1, x0:x1]
        keep = (lines[y0:y1, x0:x1] > 0) | (vert[y0:y1, x0:x1] > 0)
        sub[(sub < 250) & ~keep] = 255
        ax, ay = max(3, int(il * 0.6)), max(2, int(il * 0.45))
        if kind == "df":
            cv2.ellipse(out, (int(round(cx)), int(round(cy))), (ax, ay), -20, 0, 360, 0, -1, lineType=cv2.LINE_AA)
        else:
            cv2.ellipse(out, (int(round(cx)), int(round(cy))), (ax, ay), -20, 0, 360, 0, max(2, lt + 2), lineType=cv2.LINE_AA)
    return out


def mark_score(score, gray):
    """편집 모델의 음표 중 마름모 자리에 있는 것에 head="diamond"를 붙인다. 같은 화음의 다른 머리도(겹친 2도·3도 머리는
    찾기에서 빠지기 쉽다). 붙인 개수."""
    ds, il = find_diamond_heads(gray)
    if not ds:
        return 0
    n = 0
    hit_groups = set()
    for m in score.measures:
        for e in m.elements:
            if e.kind != "note" or not e.src_bbox:
                continue
            x, y, w, h = e.src_bbox
            ex, ey = x + w / 2.0, y + h / 2.0
            if any(abs(ex - d[1]) < il * 0.6 and abs(ey - d[2]) < il * 0.55 for d in ds):
                e.head = "diamond"
                n += 1
                if e.chord_group not in (None, -1):
                    hit_groups.add((m.number, e.chord_group))
    for m in score.measures:
        hits = [e for e in m.elements if e.kind == "note" and getattr(e, "head", "") == "diamond"]
        for e in m.elements:
            if e.kind == "note" and getattr(e, "head", "") != "diamond" and (m.number, e.chord_group) in hit_groups:
                # [v8.22] 같은 화음 번호라도 길이·빈 머리 여부가 다른 음(마름모 반주 위의 보통 타원 선율 — 점2분·2분음표)은
                # 마름모가 아니다(노래로 배우는 음악사 116·125·152~155마디: 타원 머리가 마름모로 바뀌어 그려짐)
                same = [h for h in hits if h.chord_group == e.chord_group]
                if any(h.duration_base == e.duration_base and bool(h.dotted) == bool(e.dotted) for h in same):
                    e.head = "diamond"
                    n += 1
    return n
