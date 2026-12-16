# score/engrave.py
# ---------------------------------------------------------------------------
# [v6.10] 원본 악보의 '선 굵기·진하기'를 재서 편집 악보를 같은 느낌으로 그린다(원본 이미지 기준 원칙).
#   몽금포타령 검토: 편집 화면의 기둥이 원본의 약 1.7배, 오선이 2배 굵고 새까매서 무겁고 칙칙해 보였다.
#   잰 값은 모두 '오선 간격(sp)에 대한 비율'로 저장한다 — 그리는 배율이 달라도 그대로 쓴다.
#   재지 못하면(오선 못 찾음 등) DEFAULT를 쓴다. 너무 튀는 값은 LIMITS로 자른다(흐린 스캔·굵은 사진 대비).
# ---------------------------------------------------------------------------
import numpy as np


def _ccs(img, conn=8, *a, **k):
    """[v6.30] 빈 그림이면 cv2가 죽으므로 '덩어리 없음'을 돌려준다."""
    import numpy as _np, cv2 as _cv2
    if img is None or img.size == 0 or img.shape[0] < 1 or img.shape[1] < 1:
        return 1, _np.zeros((0, 0), _np.int32), _np.zeros((1, 5), _np.int32), _np.zeros((1, 2), _np.float64)
    return _cv2.connectedComponentsWithStats(_np.ascontiguousarray(img), conn, *a, **k)


# 기본값: 표준 악보 조판 굵기보다 살짝 가늘게(SMuFL 권장 오선 0.13·기둥 0.12 — 교과서·성가 PDF는 더 가늘다)
DEFAULT = dict(staff=0.07, staff_gray=60, stem=0.10, bar=0.12, bar_gray=17, ledger=0.11)
LIMITS = dict(staff=(0.035, 0.13), staff_gray=(17, 120), bar_gray=(17, 120), stem=(0.065, 0.15), bar=(0.07, 0.18),
              ledger=(0.06, 0.16))


def _clamp(k, v):
    lo, hi = LIMITS[k]
    return float(min(hi, max(lo, v)))


def _line_profile(col):
    """세로 단면(오선 하나 주변)에서 (진하기, 굵기px). 굵기 = 잉크 양 / 가장 진한 곳의 진하기."""
    dark = 255 - col.astype(float)
    peak = dark.max()
    if peak < 60:
        return None
    ink = dark[dark > peak * 0.25].sum()
    return 255 - peak, ink / peak


def measure(gray, ctx):
    """gray: 원본(작업) 흑백 그림, ctx: 오선 정보. 반환: 비율 dict(DEFAULT와 같은 열쇠) + 'measured' 표시."""
    out = dict(DEFAULT)
    try:
        groups = ctx.get("staff_groups") or {}
        staves = [ys for line in sorted(groups) for ys in groups[line] if len(ys) >= 5]
        if not staves:
            st = ctx.get("staves") or []
            staves = [st[i * 5:(i + 1) * 5] for i in range(len(st) // 5)]
        if not staves:
            return out
        g = np.asarray(gray)
        H, W = g.shape[:2]
        left = ctx.get("staff_left") or {}
        sps = [(ys[4] - ys[0]) / 4.0 for ys in staves]
        sp = float(np.median(sps))
        if sp < 6:
            return out
        # ---- 오선: 여러 세로 단면에서 각 줄의 굵기·진하기(음표·글자가 걸친 단면은 버림)
        th, dk = [], []
        x_lo = int(min(left.values()) if left else 0) + int(12 * sp)
        bars = [b for v in (ctx.get("barlines") or {}).values() for b in (v or []) if isinstance(b, (int, float))]
        x_hi = int(max(bars)) - int(2 * sp) if bars else int(W * 0.9)
        for ys in staves[:12]:
            for x in range(x_lo, max(x_lo + 1, x_hi), max(3, int(sp * 0.37))):
                if x >= W:
                    break
                col = g[:, x]
                prof = []
                for y in ys[:5]:
                    a, b = int(y - sp * 0.3), int(y + sp * 0.3) + 1
                    mid_a, mid_b = int(y - sp * 0.5), int(y + sp * 0.5)
                    if a < 0 or b >= H:
                        prof = None
                        break
                    # 줄 사이(위아래 반 칸 지점)가 하얘야 깨끗한 단면
                    if col[mid_a] < 200 or col[min(H - 1, mid_b)] < 200:
                        prof = None
                        break
                    p = _line_profile(col[a:b])
                    if p is None or p[1] > sp * 0.25:
                        prof = None
                        break
                    prof.append(p)
                if prof:
                    for p in prof:
                        dk.append(p[0])
                        th.append(p[1])
        if len(th) >= 15:
            out["staff"] = _clamp("staff", float(np.median(th)) / sp)
            out["staff_gray"] = int(_clamp("staff_gray", float(np.median(dk))))
        # ---- 기둥·마디줄: 세로로 긴 덩어리의 가운데 높이 가로 단면
        import cv2
        ink = (g < 140).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(2.6 * sp))))
        v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
        n, lab, stats, _ = _ccs(v, connectivity=8)
        stems, barw = [], []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if w > 0.4 * sp:
                continue
            a, b = max(0, x - 3), min(W, x + w + 3)
            # 오선과 겹치지 않는 높이를 고른다: 여러 높이 가운데 잉크가 가장 적은 단면
            cand = [_line_profile(g[int(y + h * f), a:b]) for f in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
            cand = [c for c in cand if c is not None]
            if not cand:
                continue
            p = min(cand, key=lambda c: c[1])
            if h < 3.9 * sp:
                stems.append(p[1])
            elif h < 4.4 * sp:
                barw.append(p[1])                      # 오선 높이(4칸)만큼 = 마디줄
        if len(stems) >= 8:
            out["stem"] = _clamp("stem", float(np.median(stems)) / sp)
        # 마디줄: 인식된 마디줄 자리에서, 오선 사이(1.5칸 높이) 가로 단면으로 직접 잰다
        bw_, bg_ = [], []
        for line, xs in (ctx.get("barlines") or {}).items():
            ys_list = groups.get(line) or []
            for ys in ys_list[:1]:
                if len(ys) < 5:
                    continue
                for bx in xs or []:
                    if not isinstance(bx, (int, float)):
                        continue
                    for yy in (ys[0] + 1.5 * sp, ys[0] + 2.5 * sp):
                        a, b = int(bx - 0.5 * sp), int(bx + 0.5 * sp) + 1
                        if a < 0 or b > W or int(yy) >= H:
                            continue
                        p = _line_profile(g[int(yy), a:b])
                        if p is not None and p[1] < 0.35 * sp:
                            bw_.append(p[1])
                            bg_.append(p[0])
        if len(bw_) >= 4:
            out["bar"] = _clamp("bar", float(np.percentile(bw_, 35)) / sp)     # 끝세로줄(굵은 줄)은 빼려고 아래쪽 값
            out["bar_gray"] = int(_clamp("bar_gray", float(np.percentile(bg_, 35))))
        elif len(barw) >= 4:
            out["bar"] = _clamp("bar", float(np.median(barw)) / sp)
        else:
            out["bar"] = _clamp("bar", out["stem"] * 1.2)
        out["ledger"] = _clamp("ledger", max(out["staff"] * 1.5, out["stem"] * 0.9))
        out["measured"] = True
    except Exception:
        pass
    return out


def get(score):
    e = getattr(score, "engrave", None)
    return e if isinstance(e, dict) else DEFAULT


def chord_weight(gray, score, ctx):
    """[v7.43] 원본 기타 코드 글자의 굵기: 'bold' | 'regular' | None(모름).
    글자 획 굵기(거리 변환 능선값 × 2)를 글자 높이로 나눠 본다 — 보통 굵기 0.10 안팎, 굵은 글꼴 0.16 이상."""
    try:
        import cv2
        g = np.asarray(gray)
        H, W = g.shape[:2]
        ratios = []
        for m in score.measures:
            for e in m.elements:
                h = getattr(e, "harmony", None) or {}
                if h.get("x") is None or not h.get("bw") or not h.get("bh"):
                    continue
                bw, bh = float(h["bw"]), float(h["bh"])
                x0, x1 = int(max(0, h["x"] - bw / 2 - 2)), int(min(W, h["x"] + bw / 2 + 2))
                y0, y1 = int(max(0, h["y"] - bh / 2 - 2)), int(min(H, h["y"] + bh / 2 + 2))
                if x1 - x0 < 4 or y1 - y0 < 6:
                    continue
                ink = (g[y0:y1, x0:x1] < 140).astype(np.uint8)
                if ink.sum() < 20:
                    continue
                dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
                sw = 2.0 * float(np.percentile(dt[ink > 0], 90))
                ratios.append(sw / bh)
                if len(ratios) >= 40:
                    break
        if len(ratios) < 3:
            return None
        r = float(np.median(ratios))
        return "bold" if r >= 0.15 else "regular"
    except Exception:
        return None
