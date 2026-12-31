# omr_bridge/xheads.py
# ---------------------------------------------------------------------------
# [v4.50] X표 음표 머리(말붙임·손뼉 — "독도는 우리 땅"의 clap, "이어도 사나"의 말 부분)
#
# Audiveris는 X 머리를 기본으로 찾지 않는다(cross heads 설정 — 켜도 이 악보들에서는 21개 중 3개만 찾았다).
# 더 나쁜 것은, 머리 없는 4분음표 기둥을 '세로줄'로 읽어 마디가 잘게 쪼개지거나 통째로 사라지는 것이었다.
#
# 그래서 인식에 넣기 '전에' X 머리를 찾아, 인식용 사본에서만 그 자리를 검은 머리로 칠한다
# (화면의 원본 그림은 그대로). 그러면 Audiveris가 보통 음표로 읽어 박자·기둥·꼬리·마디가 바르게 나오고,
# 편집 모델을 만들 때 같은 자리를 다시 찾아 그 음표들에 'X 머리' 표시를 붙인다.
#
# 찾는 법: 오선 간격(il)을 재고, 오선을 지운 그림에서 X 본(two diagonals)과 닮은 곳을 찾은 뒤
#   · 가운데(교차점)는 잉크, 네 변의 가운데는 빈칸(X 모양 — 채운 머리·글자는 탈락)
#   · 오른쪽 위 모서리에서 위로, 또는 왼쪽 아래 모서리에서 아래로 기둥이 있다(가사의 x·× 글자는 탈락)
# ---------------------------------------------------------------------------
import cv2
import numpy as np


def staff_metrics(bw):
    """(오선 두께, 오선 간격) — 세로 잉크 토막 길이·토막 시작 간격의 최빈값."""
    runs, pairs = {}, {}
    for x in range(0, bw.shape[1], 5):
        col = bw[:, x]
        d = np.diff(np.concatenate([[0], col, [0]]))
        st = np.where(d == 1)[0]
        en = np.where(d == -1)[0]
        for a, b in zip(st, en):
            runs[b - a] = runs.get(b - a, 0) + 1
        for i in range(len(st) - 1):
            g = st[i + 1] - st[i]
            pairs[g] = pairs.get(g, 0) + 1
    if not runs or not pairs:
        return 1, 0
    return max(runs, key=runs.get), max(pairs, key=pairs.get)


_MEMO = []          # [v7.11] 같은 그림이면 지난 결과를 다시 쓴다(캐시 열쇠·인식용 사본·표시에서 여러 번 부름)


def find_x_heads(gray):
    """회색 그림 → ([(cx, cy, w, stem_side, stem_x)], il). stem_side: "up"(오른쪽 위) | "down"(왼쪽 아래)."""
    import hashlib
    key = (gray.shape, hashlib.blake2b(np.ascontiguousarray(gray[::3, ::3]).tobytes(), digest_size=16).digest())
    for k, v in _MEMO:
        if k == key:
            return list(v[0]), v[1]
    res = _find_x_heads(gray)
    _MEMO.append((key, res))
    del _MEMO[:-4]
    return list(res[0]), res[1]


def _find_x_heads(gray):
    bw = (gray < 160).astype(np.uint8)
    lt, il = staff_metrics(bw)
    if il < 8 or il > 120:
        return [], il
    # 가로 획 지우기: 오선뿐 아니라 짧은 덧줄도(덧줄 위의 X — 사랑가 9마디). X의 빗금은 가로로 0.8칸이나 이어지지 않는다.
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(il * 0.8)), 1)))
    nol = bw & (1 - lines)
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(il * 1.6))))
    s = int(round(il * 1.05))
    th = max(2, lt + 1)
    nolf = nol.astype(np.float32)
    best = []
    for sc in (0.9, 1.0, 1.12):
        w = max(7, int(round(s * sc)))
        t = np.zeros((w, w), np.float32)
        cv2.line(t, (1, 1), (w - 2, w - 2), 1.0, th)
        cv2.line(t, (w - 2, 1), (1, w - 2), 1.0, th)
        r = cv2.matchTemplate(nolf, t, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(r > 0.55)
        for y, x in zip(ys, xs):
            best.append((float(r[y, x]), x + w / 2.0, y + w / 2.0, w))
    best.sort(reverse=True)
    out = []
    H, W = bw.shape
    seen = {}                                                # [v11.10] 칸으로 나눠 이웃만 견준다. 빗금이 많은 그림에서 후보 수십만 개를 모두와 견주다 30분 넘게 걸렸다
    cell = max(1.0, il * 0.7)                                # 이미 판정한 자리(받든 버리든) — 한 자리는 가장 닮은 후보로 한 번만
    for _sc, cx, cy, w in best:
        kx, ky = int(cx // cell), int(cy // cell)
        if any(abs(cx - o[0]) < il * 0.7 and abs(cy - o[1]) < il * 0.7 for i in (kx - 1, kx, kx + 1) for j in (ky - 1, ky, ky + 1) for o in seen.get((i, j), ())):
            continue
        seen.setdefault((kx, ky), []).append((cx, cy))
        x0, y0 = int(cx - w / 2), int(cy - w / 2)
        if x0 < 0 or y0 < 0 or x0 + w > W or y0 + w > H:
            continue
        box = nol[y0:y0 + w, x0:x0 + w]
        if box.mean() > 0.45:
            continue
        c = w // 2
        q = max(1, w // 6)
        if box[c - q:c + q + 1, c - q:c + q + 1].mean() < 0.3:
            continue                                         # 가운데 교차점
        mids = (box[:q + 1, c - q:c + q + 1].mean(), box[-q - 1:, c - q:c + q + 1].mean(),
                box[c - q:c + q + 1, :q + 1].mean(), box[c - q:c + q + 1, -q - 1:].mean())
        if max(mids) > 0.35:
            continue                                         # 네 변의 가운데는 빈칸
        cq = max(2, w // 5)
        corners = (box[:cq, :cq].mean(), box[:cq, -cq:].mean(), box[-cq:, :cq].mean(), box[-cq:, -cq:].mean())
        if min(corners) < 0.12:
            continue                                         # 네 모서리까지 획이 닿는다(중괄호 끝·마름모 머리는 탈락)
        # 모서리 너머 대각선 연장에는 잉크가 없다(X 획은 거기서 끝난다). 맞붙은 마름모 머리 둘(화성 배음)은
        # 맞닿은 곳이 X처럼 보이지만 변이 모서리 너머로 이어진다(노래로 배우는 음악사 1쪽).
        ext = 0
        for dx_, dy_ in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            px, py = int(round(cx + dx_ * 0.78 * w)), int(round(cy + dy_ * 0.78 * w))
            if 1 <= px < W - 1 and 1 <= py < H - 1 and nol[py - 1:py + 2, px - 1:px + 2].mean() > 0.3:
                ext += 1
        # 맞붙은 마름모 둘: 위·아래(또는 좌·우) 꼭짓점이 가운데에서 w만큼 떨어진 곳에 있다
        for px, py in ((cx, cy - w), (cx, cy + w), (cx - w, cy), (cx + w, cy)):
            px, py = int(round(px)), int(round(py))
            if 1 <= px < W - 1 and 1 <= py < H - 1 and nol[py - 1:py + 2, px - 1:px + 2].mean() > 0.3:
                ext += 1
        if ext >= 2:
            continue
        stem = None
        for side, xs_, (ya, yb) in (("up", range(x0 + w - 4, x0 + w + 3), (y0 - int(il * 2.5), y0 + 2)),
                                    ("down", range(x0 - 3, x0 + 4), (y0 + w - 2, y0 + w + int(il * 2.5)))):
            ya, yb = max(0, ya), min(H, yb)
            if yb - ya < il:
                continue
            for xx in xs_:
                if 0 <= xx < W and vert[ya:yb, xx].mean() > 0.85:
                    stem = (side, xx)
                    break
            if stem:
                break
        if not stem:
            continue
        # 위아래로 모두 뻗은 세로선은 기둥이 아니라 마디선(중괄호 옆 줄 머리 선 등)
        xx = stem[1]
        ya_, yb_ = max(0, y0 - int(il * 1.5)), y0
        yc_, yd_ = y0 + w, min(H, y0 + w + int(il * 1.5))
        if yb_ - ya_ > 2 and yd_ - yc_ > 2 and vert[ya_:yb_, xx].mean() > 0.85 and vert[yc_:yd_, xx].mean() > 0.85:
            continue
        out.append((cx, cy, w, stem[0], stem[1]))
    return out, il


def paint_heads(gray, xs, il):
    """인식용 사본: X 자리를 지우고 검은 머리(살짝 기운 타원)를 칠한다. 오선은 남긴다."""
    if not xs:
        return gray
    out = gray.copy()
    bw = (gray < 160).astype(np.uint8)
    # [v6.60] 덧줄(1.3칸 이상 가로 획)도 남긴다 — 예전엔 오선(3칸 이상)만 남겨 덧줄 위·아래 X 머리의 덧줄이 지워졌고,
    # 덧줄 없는 머리를 Audiveris가 읽지 못했다(사랑가 1·6마디의 오선 아래 X 음표 4개)
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(il * 1.3)), 1)))
    for cx, cy, w, side, sx in xs:
        mg = max(2, int(round(il * 0.25)))               # X 끝이 본보다 조금 클 수 있다 — 넉넉히 지운다
        x0, y0 = max(0, int(cx - w / 2) - mg), max(0, int(cy - w / 2) - mg)
        x1, y1 = min(out.shape[1], int(cx + w / 2) + mg + 1), min(out.shape[0], int(cy + w / 2) + mg + 1)
        sub = out[y0:y1, x0:x1]
        keep = (lines[y0:y1, x0:x1] > 0)
        # 기둥 자리(가장자리 세로줄)는 남긴다
        sxl = int(sx) - x0
        cyl = int(round(cy)) - y0
        cols = np.zeros_like(keep)
        if side == "up":                                 # 기둥은 머리 가운데 위쪽만(아래로 삐친 X 획은 지운다)
            cols[:cyl, max(0, sxl - 2):sxl + 3] = True
        else:
            cols[cyl:, max(0, sxl - 2):sxl + 3] = True
        sub[(sub < 250) & ~keep & ~cols] = 255           # 흐린 가장자리 화소까지
        cv2.ellipse(out, (int(round(cx)), int(round(cy))), (max(3, int(il * 0.6)), max(2, int(il * 0.45))),
                    -20, 0, 360, 0, -1, lineType=cv2.LINE_AA)
    return out


def mark_score(score, gray, ctx_il=None):
    """편집 모델의 음표 중 X 머리 자리에 있는 것에 head="x"를 붙인다. 붙인 개수."""
    xs, il = find_x_heads(gray)
    if not xs:
        return 0
    n = 0
    for m in score.measures:
        for e in m.elements:
            if e.kind != "note" or not e.src_bbox:
                continue
            x, y, w, h = e.src_bbox
            ex, ey = x + w / 2.0, y + h / 2.0
            if any(abs(ex - cx) < il * 0.6 and abs(ey - cy) < il * 0.5 for cx, cy, *_ in xs):
                e.head = "x"
                n += 1
    return n
