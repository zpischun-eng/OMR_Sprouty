# omr_bridge/ink_prep.py
# ---------------------------------------------------------------------------
# [v3.80] 색으로 인쇄된 악보를 Audiveris에 넣기 전에 '잉크는 검게' 바꾼다.
# 그냥 회색으로 바꾸면 노랑·연두·주황 음표 머리가 거의 흰색이 되어 사라지고(붐웨커 색음표 악보: 머리의 절반을
# 놓침), 빨간 잉크 악보는 오선이 흐려져 "오선을 찾지 못함"으로 실패했다(성가 183번).
#   · 색이 있는 화소(가장 밝은 채널 − 가장 어두운 채널이 큰 화소)는 가장 어두운 채널 값을 쓴다
#     (노랑 (255,220,0) → 0 = 검정).
#   · 단, 넓게 칠한 색 면(추임새 말풍선·강조 상자·바탕색)은 그대로 둔다 — 검은 덩어리가 되면 기호로 오인된다.
#     '굵기'로 가른다: 반지름 (그림 폭/110)짜리 침식에서 살아남는 색 덩어리 = 넓은 면.
# 원본 그림(화면 표시용)은 건드리지 않고, 인식에 넣을 사본만 만든다.
# ---------------------------------------------------------------------------
import cv2
import numpy as np


def has_color(rgb, min_frac=0.0005):
    """색 화소가 의미 있게 있는가(회색 스캔의 미세한 색 번짐은 무시)."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return False
    small = rgb[::3, ::3, :3].astype(np.int16)
    sat = small.max(axis=2) - small.min(axis=2)
    return float((sat > 70).mean()) >= min_frac


def ink_gray(rgb):
    """RGB(또는 BGR — 채널 순서는 상관없다) 그림 → 인식용 회색 그림(uint8)."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return rgb if rgb.ndim == 2 else rgb[:, :, 0]
    c = rgb[:, :, :3]
    mx, mn = c.max(axis=2), c.min(axis=2)
    luma = (0.299 * c[:, :, 0] + 0.587 * c[:, :, 1] + 0.114 * c[:, :, 2]).astype(np.uint8)
    colored = ((mx.astype(np.int16) - mn) > 70).astype(np.uint8)
    if not colored.any():
        return luma
    r = max(6, int(round(c.shape[1] / 110.0)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode(colored, k)
    if core.any():
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (r + 3) + 1, 2 * (r + 3) + 1))
        big = cv2.dilate(core, k2) & colored            # 넓은 색 면(말풍선·상자)
    else:
        big = np.zeros_like(colored)
    thin = (colored == 1) & (big == 0)
    out = luma.copy()
    out[thin] = np.minimum(luma, mn)[thin]
    return out


def paint_x_heads(gray):
    """[v4.50] X 머리를 찾아 검은 머리로 칠한 사본과 개수를 돌려준다(없으면 원본 그대로, 0).
    [v6.83] 마름모 머리도 타원 머리로 칠한다(꽉 찬 것 → 검은 타원, 속 빈 것 → 빈 타원)."""
    n = 0
    try:
        from omr_bridge import xheads
        xs, il = xheads.find_x_heads(gray)
        if xs:
            gray, n = xheads.paint_heads(gray, xs, il), len(xs)
    except Exception:
        pass
    try:
        from omr_bridge import dheads
        ds, il = dheads.find_diamond_heads(gray)
        if ds:
            gray, n = dheads.paint_heads(gray, ds, il), n + len(ds)
    except Exception:
        pass
    return gray, n


def cut_dangling_bars(gray):
    """[v6.83] 5선 보표에서 아래로 길게 뻗어 '다른 5선 보표가 아닌 곳'(한 줄 타악기 줄·가사 상자)까지 내려간 세로줄을
    보표 밑에서 끊는다(인식용 사본만). Audiveris는 그런 줄을 마디줄로 받지 않아 그 줄 전체가 한 마디로 합쳐졌다
    (Sorry Sorry 1줄: 마디 4개 → 1개, 음표 24개가 사라짐). 반환 (그림, 끊은 수)."""
    from omr_bridge import dheads, xheads
    bw = (gray < 160).astype(np.uint8)
    lt, il = xheads.staff_metrics(bw)
    if il < 8 or il > 120:
        return gray, 0
    st = dheads.staves(bw, il)
    if not st:
        return gray, 0
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(il * 3))))
    out, n = gray, 0
    H, W = bw.shape
    tops = sorted(s_[0] for s_ in st)
    for s_ in st:
        y4 = int(round(s_[4]))
        nxt = [t for t in tops if t > s_[4] + 1]
        nxt_top = nxt[0] if nxt else H
        yb = int(y4 + 1.5 * il)
        if yb >= H:
            continue
        cols = np.where(vert[yb] > 0)[0]
        if not len(cols):
            continue
        groups, cur = [], [cols[0]]
        for c in cols[1:]:
            if c - cur[-1] <= 1:
                cur.append(c)
            else:
                groups.append(cur)
                cur = [c]
        groups.append(cur)
        cut_ends, n0 = [], n
        mid_cols = np.where(bw[int(round(s_[2])) - 1:int(round(s_[2])) + 2].any(axis=0))[0]
        x_end = int(mid_cols[-1]) if len(mid_cols) else W
        for g in groups:
            x0, x1 = int(g[0]), int(g[-1])
            if x1 - x0 > 0.5 * il:
                continue
            xc = (x0 + x1) // 2
            if vert[int(s_[0]) + 2:y4, xc].mean() < 0.95:
                continue                                   # 보표 안(맨 윗줄부터)에서 시작한 세로줄만
            ya = int(s_[0] - 1.0 * il)
            if ya >= 0 and bw[ya:int(s_[0] - 0.3 * il), max(0, x0 - 1):x1 + 2].any():
                continue                                   # 맨 윗줄 위로도 이어지면 기둥(보표 위 음표)
            # 옆으로 붙은 잉크(음표 머리·꼬리)가 없어야 마디줄 — 오선 줄 자리는 빼고 본다
            lines_ = cv2.morphologyEx(bw[int(s_[0]) - 2:y4 + 3], cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(il * 2)), 1)))
            band = bw[int(s_[0]) - 2:y4 + 3] & (1 - lines_)
            lx0, lx1 = max(0, x0 - int(0.45 * il)), min(W, x1 + int(0.45 * il) + 1)
            side = band[:, lx0:lx1].copy()
            side[:, max(0, x0 - 1 - lx0):x1 + 2 - lx0] = 0
            if side.sum() > 0.6 * il * il * 0.3:
                continue
            y = y4
            while y < H and vert[y, max(0, x0 - 1):x1 + 2].any():
                y += 1
            if y - y4 < 2 * il:
                continue
            if nxt and y >= nxt_top - 0.6 * il:
                continue                                   # 다음 5선 보표까지 이어지는 정상 마디줄(큰보표)
            # 끝이 '한 줄 오선'(길게 가로지르는 줄 하나, 위아래 1·2칸에 다른 오선 줄 없음)에 닿은 것만 끊는다
            def _hline(yy):
                if not (0 <= yy < H):
                    return False
                r = bw[max(0, yy - 2):yy + 3, max(0, xc - int(4 * il)):min(W, xc + int(4 * il))].any(axis=0)
                return r.mean() > 0.9
            hits = [yy for yy in range(int(y - 1.2 * il), y + 3) if _hline(yy)]
            if not hits:
                continue
            ye = hits[0]
            if sum(_hline(int(ye + k * il)) for k in (-2, -1, 1, 2)) >= 2:
                continue                                   # 5선 보표의 줄이다
            if out is gray:
                out = gray.copy()
            out[y4 + max(1, lt):y, max(0, x0 - 1):x1 + 2] = 255
            n += 1
            cut_ends.append(y)
        # [v7.00] 이 줄에서 마디줄을 끊었으면(= 아래에 한 줄 타악기 줄이 붙은 줄) 줄 끝의 끝세로줄·도돌이표(굵은 줄
        # 포함)도 같은 높이까지 끊는다 — 그대로 두면 Audiveris가 끝 마디줄을 못 읽어 끝 마디의 오선·도돌이표가 빠진다
        if n > n0:
            y_cut = max(cut_ends)
            for g in groups:
                x0, x1 = int(g[0]), int(g[-1])
                if x1 < x_end - 2 * il or x1 - x0 > 1.2 * il:
                    continue
                if vert[int(s_[0]) + 2:y4, (x0 + x1) // 2].mean() < 0.95:
                    continue
                out[y4 + max(1, lt):y_cut, max(0, x0 - 1):x1 + 2] = 255
                n += 1
    return out, n


def needs_prep_tag(img_bgr) -> str:
    """캐시 열쇠에 더할 표시 — 인식 전처리가 그림을 바꾸는 경우(색 잉크, X 머리)."""
    tag = ""
    try:
        if has_color(img_bgr):
            tag += "+ink1"
        from omr_bridge import xheads
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
        if xheads.find_x_heads(g)[0]:
            tag += "+xh2"
        from omr_bridge import dheads
        if dheads.find_diamond_heads(g)[0]:
            tag += "+dh1"                                 # [v6.83] 마름모 머리
        if cut_dangling_bars(g)[1]:
            tag += "+cb2"                                 # [v6.83] 늘어진 마디줄 끊기
    except Exception:
        pass
    return tag


def prepare_for_omr(image_path, work_dir):
    """색 있는 그림이면 인식용 사본 경로를, 아니면 원래 경로를 돌려준다."""
    from pathlib import Path
    try:
        buf = np.fromfile(str(image_path), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return str(image_path)
        colored = has_color(img)
        g = ink_gray(img) if colored else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g, n_x = paint_x_heads(g)                     # [v4.50] X 머리 → 인식용 사본에서만 검은 머리로
        try:
            g, n_cut = cut_dangling_bars(g)           # [v6.83] 보표 밖으로 늘어진 마디줄 끊기
        except Exception:
            n_cut = 0
        if not colored and not n_x and not n_cut:
            return str(image_path)
        out = Path(work_dir) / f"ink_{Path(image_path).stem}.png"
        ok, enc = cv2.imencode(".png", g)
        if not ok:
            return str(image_path)
        with open(out, "wb") as f:
            f.write(enc.tobytes())
        return str(out)
    except Exception:
        return str(image_path)
