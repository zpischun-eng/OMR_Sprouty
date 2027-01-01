# omr_bridge/ink_check.py
# ---------------------------------------------------------------------------
# [v1.40 미인식 보완] 원본 그림에서 'Audiveris가 인식하지 못한 잉크'를 찾고, 빠진 음표 머리마다
# 넣을 음표를 제안한다.
#
# 방법(B): 원본 잉크 − Audiveris가 인식한 모든 기호의 원본 위 상자(.omr inter의 bounds — 머리·기둥·
# 빔·점·임시표·덧줄·쉼표·음자리표…) − 오선 − 가는 곡선. 남는 덩어리가 미인식 잉크다. 우리 편집 악보
# 그림과 겹치는 방식(A)은 글꼴·모양 차이가 잡음이 되어(빔 두께·가사 글꼴 등) 기각했다 — .omr 상자는
# 원본 좌표 그대로라 위치 오차가 없다. 묶음 상자(head-chord·beam-group 등)와 이음줄·쐐기 상자는 넓은
# 영역을 덮어 그 안의 빠진 기호를 가리므로 쓰지 않는다. 덧줄 상자도 쓰지 않는다 — 빠진 머리 한가운데를
# 지나가 머리를 위아래 두 조각으로 잘라 버린다("교회" 7마디 A3). 덧줄은 가로선 지우기로 처리한다.
#
# 제안: 빠진 머리마다 음높이(세로 위치 + 그 자리 음자리표·조표), 박 위치(같은 줄 다른 보표 포함,
# 마디를 꼭 채운 줄의 같은 자리), 길이(검정/빈 머리 + 그 성부의 빈 박), 성부(원본에서 찾은 기둥
# 방향)를 정한다. 같은 박에 이미 음이 있는 성부면 화음 구성음으로 제안한다. 자동으로 넣지 않는다.
# ---------------------------------------------------------------------------
import zipfile
import xml.etree.ElementTree as ET

import cv2
import os
import numpy as np


def _ccs(img, conn=8, *a, **k):
    """[v6.30] 빈 그림이면 cv2가 죽으므로 '덩어리 없음'을 돌려준다."""
    import numpy as _np, cv2 as _cv2
    if img is None or img.size == 0 or img.shape[0] < 1 or img.shape[1] < 1:
        return 1, _np.zeros((0, 0), _np.int32), _np.zeros((1, 5), _np.int32), _np.zeros((1, 2), _np.float64)
    return _cv2.connectedComponentsWithStats(_np.ascontiguousarray(img), conn, *a, **k)


# 덮는 영역이 넓어 그 안의 빠진 기호를 가리는 묶음·곡선 inter는 '인식됨'으로 치지 않는다
_SKIP = {"head-chord", "rest-chord", "beam-group", "key", "time-pair", "slur", "wedge", "sheet", "ledger",
         "page", "system", "staff", "part", "measure", "stack", "bounds", "lyric-line", "sentence",
         "ending", "segment"}


_ROOT_MEMO = []      # [v7.13] [(열쇠, 루트)] — 한 페이지를 만들며 같은 .omr을 수십 번 읽었다(읽기 전용으로만 쓴다)


def _sheet_root(omr_path, sheet=1):
    """[v2.00] .omr 안의 sheet#N/sheet#N.xml 루트(여러 페이지 책 지원). [v7.13] 같은 파일·같은 수정 시각이면 다시 쓴다
    — 돌려받은 트리를 고치지 말 것."""
    import os as _os
    try:
        st_ = _os.stat(omr_path)
        key = (str(omr_path), int(sheet), st_.st_mtime_ns, st_.st_size)
    except OSError:
        key = None
    if key is not None:
        for k_, r_ in _ROOT_MEMO:
            if k_ == key:
                return r_
    r_ = _sheet_root_read(omr_path, sheet)
    if key is not None:
        _ROOT_MEMO.append((key, r_))
        del _ROOT_MEMO[:-6]
    return r_


def _sheet_root_read(omr_path, sheet=1):
    with zipfile.ZipFile(omr_path) as z:
        want = f"sheet#{sheet}/sheet#{sheet}.xml"
        names = z.namelist()
        name = want if want in names else next(
            (n for n in names if n.endswith(".xml") and n.startswith("sheet#")), None)
        return ET.fromstring(z.read(name))


def _trace_curve(mask, x_off, y_off):
    """[v2.30] 원본 잉크(부울 배열)에서 이음줄 곡선을 따낸다: 열마다 잉크의 가운데 y → 양 끝과 가장 많이 휜
    점을 지나는 2차 곡선을 3차 곡선(x1,y1,c1x,c1y,c2x,c2y,x2,y2)으로. 잉크가 모자라면 None."""
    cols = [(c, float(np.nonzero(mask[:, c])[0].mean())) for c in range(mask.shape[1]) if mask[:, c].any()]
    if len(cols) < 4:
        return None
    (xa, ya), (xb, yb) = cols[0], cols[-1]
    base = lambda x: ya + (yb - ya) * (x - xa) / max(1e-6, xb - xa)
    xm, ym = max(cols, key=lambda p: abs(p[1] - base(p[0])))
    # 꼭짓점(t=1/2)이 (xm, ym)인 2차 곡선의 제어점 Q = 2·P(1/2) − (P0+P2)/2
    qx, qy = 2 * xm - (xa + xb) / 2.0, 2 * ym - (ya + yb) / 2.0
    c1 = (xa + 2.0 / 3 * (qx - xa), ya + 2.0 / 3 * (qy - ya))
    c2 = (xb + 2.0 / 3 * (qx - xb), yb + 2.0 / 3 * (qy - yb))
    return (xa + x_off, ya + y_off, c1[0] + x_off, c1[1] + y_off, c2[0] + x_off, c2[1] + y_off,
            xb + x_off, yb + y_off)


_CURVE_CACHE = {}


def _slur_curves(omr_path, sheet=1):
    """_omr_boxes의 이음줄 상자와 같은 차례의 원본 곡선 목록(없으면 None)."""
    key = (omr_path, sheet)
    if key not in _CURVE_CACHE:
        root = _sheet_root(omr_path, sheet)
        out = []
        for el in root.iter():
            b = el.find("bounds")
            if b is None or el.tag != "slur":
                continue
            c = el.find("curve")
            try:
                out.append(tuple(float(c.get(k)) for k in ("x1", "y1", "ctrlx1", "ctrly1", "ctrlx2", "ctrly2",
                                                           "x2", "y2")) if c is not None else None)
            except (TypeError, ValueError):
                out.append(None)
        _CURVE_CACHE[key] = out
    return _CURVE_CACHE[key]


def _omr_boxes(omr_path, sheet=1):
    """(인식된 기호 상자들, 이음줄 상자들) — Audiveris 이미지 좌표."""
    root = _sheet_root(omr_path, sheet)
    boxes, slurs, heads = [], [], []
    for el in root.iter():
        b = el.find("bounds")
        if b is None:
            continue
        try:
            x, y, w, h = (float(b.get(k)) for k in ("x", "y", "w", "h"))
        except (TypeError, ValueError):
            continue
        if el.tag == "slur":
            slurs.append((x, y, w, h))
        elif el.tag not in _SKIP:
            boxes.append((x, y, w, h))
        if el.tag == "head":
            heads.append((x, y, w, h, el.get("shape") or ""))
    return boxes, slurs, heads


def _gray(img_bgr, scale):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    if scale != 1.0:
        # [v6.30] ctx 좌표는 Audiveris에 넣은 그림 기준(원본 × 배율)이다. 예전엔 1/배율로 줄여서 배율 재시도
        # 악보(즐거운봄 등)에서 좌표가 어긋나고, 빈 띠를 넘겨 cv2가 죽었다.
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return gray


def _head_ink(gray, box):
    """머리 상자 안 잉크: (안쪽 타원 비율, 테두리 띠 비율)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    sub = (gray[max(0, y0):y1, max(0, x0):x1] < 140).astype(np.uint8)
    if sub.size == 0:
        return 0.0, 0.0
    H_, W_ = sub.shape
    yy, xx = np.mgrid[0:H_, 0:W_]
    r = ((xx - W_ / 2) / (W_ / 2)) ** 2 + ((yy - H_ / 2) / (H_ / 2)) ** 2
    inner = sub[r < 0.35]
    ring = sub[(r >= 0.45) & (r < 1.0)]
    return (float(inner.mean()) if inner.size else 0.0), (float(ring.mean()) if ring.size else 0.0)


def _is_head_ink(gray, box, il):
    """[v2.01] 진짜 머리 모양인가 — 검정 머리는 안이 꽉 차고(0.9 이상), 빈 머리는 안이 비고(0.5 미만) 테두리가
    또렷하며(0.6 이상) 키가 보통 머리만 하다(0.85칸 이상). 이음줄 가운데 굵은 부분·악센트 조각은 안쪽이
    0.34~0.74라 걸러진다("교회" 28·32·37·54마디). 반환: (머리인가, 빈 머리인가)."""
    inner, ring = _head_ink(gray, box)
    if inner >= 0.9:
        return True, False
    if inner < 0.5 and ring >= 0.6 and (box[3] - box[1]) >= 0.85 * il:
        return True, True
    return False, False


def _flag_tip_of(gray, box, heads, il):
    """[v6.83] 작은 머리 후보(box = x, y, w, h)가 다른 음표 기둥 끝의 꼬리 뭉치인가: 같은 세로 자리(머리 폭 안)에
    인식된 머리가 2~4.5칸 떨어져 있고 그 사이를 기둥이 잇는다."""
    H, W = gray.shape[:2]
    gx, gy, gw, gh = box
    gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
    for hx, hy, hw, hh, _sh in heads:
        if not (hx - 0.6 * il <= gcx <= hx + hw + 1.0 * il):
            continue
        hcy = hy + hh / 2.0
        if not (2.0 * il <= abs(gcy - hcy) <= 4.5 * il):
            continue
        ya, yb = int(min(hcy, gcy) + 0.6 * il), int(max(hcy, gcy) - 0.3 * il)
        if yb - ya < 3:
            continue
        for c in range(int(hx - 2), int(hx + hw + 3)):
            if 0 <= c < W and (gray[max(0, ya):min(H, yb), c] < 140).mean() > 0.85:
                return True
    return False


def find_unrecognized(img_bgr, omr_path, staff_groups, score, scale=1.0):
    """반환: [{"kind": "head"|"dot"|"other", "box": (x0,y0,x1,y1), "line", "staff_no", "il",
    "hollow": bool}] — Audiveris 이미지 좌표."""
    if img_bgr is None or not staff_groups or not omr_path:
        return []
    gray = _gray(img_bgr, scale)
    H, W = gray.shape[:2]
    boxes, slurs, omr_heads = _omr_boxes(omr_path, getattr(score, "_omr_sheet", 1))
    # [v4.80] 작은 머리 보조 인식(작은 음표가 섞인 2부 합창 — audiveris_runner.small_heads_omr)의 머리를 더한다.
    # 본 인식이 못 찾은 자리의 작은 머리만 '빠진 머리' 후보가 된다.
    small_omr = getattr(score, "_omr_small_path", None)
    if small_omr:
        try:
            _b2, _s2, heads2 = _omr_boxes(small_omr, getattr(score, "_omr_small_sheet", 1))
            _gs = _gray(img_bgr, scale)
            _ils = [(g[4] - g[0]) / 4.0 for gs in staff_groups.values() for g in gs]
            _il = float(np.median(_ils)) if _ils else 20.0
            for hx, hy, hw, hh, shape in heads2:
                if "SMALL" not in shape:
                    continue
                if _flag_tip_of(_gs, (hx, hy, hw, hh), omr_heads, _il):
                    continue                          # [v6.83] 보통 음표 꼬리 끝(음악사 19·21마디의 가짜 꾸밈음)
                if any(abs(hx + hw / 2 - (x + w / 2)) < 0.6 * max(w, hw) and abs(hy + hh / 2 - (y + h / 2)) < 0.6 * max(h, hh)
                       for x, y, w, h, _sh in omr_heads):
                    continue
                omr_heads.append((hx, hy, hw, hh, shape))
                boxes.append((hx, hy, hw, hh))
        except Exception:
            pass
    ink = (gray < 140).astype(np.uint8)
    ils = [(g[4] - g[0]) / 4.0 for gs in staff_groups.values() for g in gs]
    il0 = float(np.median(ils)) if ils else 20.0
    cover = np.zeros_like(ink)
    pad = max(2, int(il0 * 0.15))
    for x, y, w, h in boxes:
        cover[max(0, int(y) - pad):int(y + h) + pad, max(0, int(x) - pad):int(x + w) + pad] = 1
    resid = ink & (1 - cover)
    k = max(3, int(il0 * 2))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    resid &= (1 - lines)
    # 오선·덧줄을 지우면 그 줄 위에 걸친 머리가 위아래로 갈라진다 → 세로로 얇게 다시 잇는다
    resid = cv2.morphologyEx(resid, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(il0 * 0.35)))))
    resid = cv2.morphologyEx(resid, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(il0 * 0.3)),) * 2))
    x_lo = {}
    for m in score.measures:
        for e in m.elements:
            if e.src_bbox:
                x_lo[m.system] = min(x_lo.get(m.system, 1e9), e.src_bbox[0])
    out = []
    # (v2.32 검토: 인식된 머리 둘레를 훑어 빠진 빈 머리를 찾는 방법 — 스캔 악보에서는 화음 머리 사이 공간·
    #  빔 사이 등을 빈 머리로 잘못 봐 오탐이 많아 쓰지 않는다. scan_missing_chord_heads는 참고로 남김)
    # [v1.40] Audiveris가 머리로 '인식은 했지만' 음악(MusicXML)에는 넣지 않은 머리("교회" 9마디 오른손
    # F♯4: NOTEHEAD_BLACK 0.789 + 기둥까지 있는데 마디에서 빠짐). 편집 모델의 어느 음과도 위치가 맞지 않는
    # 머리 inter를 '빠진 머리'로 더한다(잉크 덩어리보다 확실한 근거).
    model_boxes = [e.src_bbox for m in score.measures for e in m.elements if e.src_bbox]
    phantoms = getattr(score, "_phantom_heads", None) or []
    for hx, hy, hw, hh, shape in omr_heads:
        if any(abs(bx - hx) <= 4 and abs(by - hy) <= 4 for bx, by, _bw, _bh in model_boxes):
            continue
        if any(abs(px - hx) <= 4 and abs(py - hy) <= 4 for px, py in phantoms):
            continue                                   # [v2.01] 유령 머리로 지운 것
        cy = hy + hh / 2.0
        for line, groups in staff_groups.items():
            for i, ys in enumerate(groups):
                il = (ys[4] - ys[0]) / 4.0
                if ys[0] - 2.5 * il <= cy <= ys[4] + 2.5 * il and hx >= x_lo.get(line, 1e9) - il0 * 1.5:
                    box_ = (int(hx), int(hy), int(hx + hw), int(hy + hh))
                    ok_, _hol = _is_head_ink(gray, box_, il * (0.7 if "SMALL" in shape else 1.0))
                    if not ok_:
                        continue                       # 머리 모양 잉크가 아니다
                    out.append({"kind": "head", "box": box_,
                                "line": line, "staff_no": i + 1, "il": il, "from_omr": True,
                                "hollow": shape in ("NOTEHEAD_VOID", "WHOLE_NOTE", "BREVE",
                                                    "NOTEHEAD_VOID_SMALL", "WHOLE_NOTE_SMALL"),
                                "small": "SMALL" in shape})
    for line, groups in staff_groups.items():
        if line not in x_lo:
            continue
        xl = int(max(0, x_lo[line] - il0 * 1.5))      # 줄 머리(괄호·음자리표·조표)는 제외
        for i, ys in enumerate(groups):
            il = (ys[4] - ys[0]) / 4.0
            if il <= 2:
                continue
            y0, y1 = max(0, int(ys[0] - 2.5 * il)), min(H, int(ys[4] + 2.5 * il))
            band = resid[y0:y1, xl:W]
            if band.size == 0 or band.shape[0] < 2 or band.shape[1] < 2:
                continue                               # [v6.30] 빈 띠는 건너뛴다(cv2가 죽는다)
            n, _lab, st, _c = _ccs(np.ascontiguousarray(band), 8)
            for j in range(1, n):
                bx, by, bw, bh, area = st[j]
                if area < 0.08 * il * il:
                    continue
                gx0, gy0 = bx + xl, by + y0
                gx1, gy1 = gx0 + bw, gy0 + bh
                cy = (gy0 + gy1) / 2.0
                kind = None
                if bw < 0.75 * il and bh < 0.75 * il:
                    # 점: 오선 안팎 1칸 안(아래 가사 줄의 '–'는 제외), 납작하지 않음, 이음줄 끝 조각 제외
                    if ys[0] - il <= cy <= ys[4] + il and bh >= 0.25 * il and bw <= 2 * bh and \
                            not any(sx <= (gx0 + gx1) / 2 <= sx + sw and sy <= cy <= sy + sh
                                    for sx, sy, sw, sh in slurs):
                        kind = "dot"
                elif 0.7 * il <= bw <= 2.9 * il and 0.6 * il <= bh <= 1.6 * il:
                    kind = "head"                         # (2.0칸 넘으면 덧줄이 양옆으로 붙은 머리)
                    # 머리는 꽉 찬 타원(상자의 55% 이상) — 기둥을 가로지르는 이음줄 조각(비스듬·얇음) 제외
                    if area < 0.55 * bw * bh and bw <= 2.0 * il:
                        kind = "other"
                    # 세로 획 '둘'이 덩어리를 위아래로 꿰뚫으면 ♯·♮ 같은 임시표 — 머리가 아니다. 획 하나는
                    # 머리 위아래로 기둥이 이어진 경우(2도로 붙은 두 음의 위·아래 기둥, "교회" 5마디)라 남긴다.
                    # (기둥 한쪽만이면 꿰뚫는 비율 ~0.6, 꿰뚫는 획은 ~0.8 이상)
                    else:
                        strong = [c for c in range(int(gx0), int(gx1))
                                  if (gray[max(0, int(gy0 - il)):int(gy1 + il), c] < 140).mean() > 0.72]
                        runs = sum(1 for i_, c in enumerate(strong) if i_ == 0 or c - strong[i_ - 1] > 2)
                        if runs >= 2:
                            kind = "other"
                else:
                    kind = "other"
                if kind is None:
                    continue
                if kind == "other" and any(sx - 0.3 * il <= (gx0 + gx1) / 2 <= sx + sw + 0.3 * il and
                                           sy - 0.3 * il <= cy <= sy + sh + 0.3 * il
                                           for sx, sy, sw, sh in slurs):
                    continue        # [v1.42] 인식된 이음줄의 굵은 부분 — 인식된 것이다(13마디 첫 이음줄 오표시)
                hollow = False
                if kind == "head":
                    ok_, hollow = _is_head_ink(gray, (gx0, gy0, gx1, gy1), il)
                    if not ok_:
                        kind = "other"                 # [v2.01] 머리 모양 잉크가 아니다(이음줄·악센트 조각)
                out.append({"kind": kind, "box": (int(gx0), int(gy0), int(gx1), int(gy1)),
                            "line": line, "staff_no": i + 1, "il": il, "hollow": bool(hollow)})
    return out


def _ring_all_around(gray, box, il, staff_ys):
    """빈 머리 엄격 판정: 오선 줄 행은 빼고, 테두리를 8방향으로 나눠 6방향 이상(왼쪽·오른쪽 포함)에 잉크가
    있고 안쪽이 비어야 한다(오선 사이 공간·기둥 한 줄로는 통과 못 함)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    sub = (gray[y0:y1, x0:x1] < 140)
    if sub.size == 0:
        return False
    H_, W_ = sub.shape
    yy, xx = np.mgrid[0:H_, 0:W_]
    valid = np.ones_like(sub, bool)
    for ly in staff_ys:
        r = int(round(ly)) - y0
        valid[max(0, r - 2):max(0, r + 3), :] = False
    cxr, cyr = (W_ - 1) / 2.0, (H_ - 1) / 2.0
    r = ((xx - cxr) / (W_ / 2.0)) ** 2 + ((yy - cyr) / (H_ / 2.0)) ** 2
    inner = sub[(r < 0.3) & valid]
    if inner.size and inner.mean() > 0.35:
        return False
    ring = (r >= 0.45) & (r < 1.0) & valid
    ang = np.arctan2(yy - cyr, xx - cxr)
    sec = ((ang + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    known, inked = 0, set()
    for k in range(8):
        sel = ring & (sec == k)
        if sel.sum() < 4:
            continue
        known += 1
        if sub[sel].mean() > 0.35:
            inked.add(k)
    left = {3, 4} & inked
    right = {0, 7} & inked
    return known >= 5 and len(inked) >= 6 and bool(left) and bool(right)


def scan_missing_chord_heads(score, gray, staff_groups):
    """[v2.32 화음 짝 머리 찾기 — 실사용] 인식된 머리 바로 위·아래(같은 열, 2도면 옆으로 비킨 자리)에 원본의
    머리 모양 잉크가 있는데 인식된 음이 없으면 빠진 머리로 본다. ("교회" 9마디 오른손 G♯4 2분음표: F♯4 머리와
    2도로 겹쳐, 미인식 잉크 찾기에서는 F♯4의 인식 상자 안이라 가려졌다. Audiveris도 머리·위 기둥 모두 못 읽음.)
    판정은 _is_head_ink(빈 머리: 안 비고 테두리 또렷, 검정: 안 꽉 참)."""
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = staff_groups.get(m.system) or []
        heads = [e for e in m.elements if e.kind == "note" and e.src_bbox and not e.is_grace]
        for e in heads:
            if e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            x, y, w, h = e.src_bbox
            cx, cy = x + w / 2.0, y + h / 2.0
            for k in (-4, -3, -2, -1, 1, 2, 3, 4):
                ny = cy + k * il / 2.0
                dxs = (-w, w) if abs(k) == 1 else (0.0,)
                for dx in dxs:
                    nx = cx + dx
                    box = (int(nx - w / 2), int(ny - h / 2), int(nx + w / 2), int(ny + h / 2))
                    if box[0] < 0 or box[1] < 0 or box[2] >= W or box[3] >= H:
                        continue
                    if any(abs((o.src_bbox[0] + o.src_bbox[2] / 2) - nx) < 0.6 * w and
                           abs((o.src_bbox[1] + o.src_bbox[3] / 2) - ny) < 0.35 * il
                           for o in m.elements if o.src_bbox):
                        continue                      # 이미 인식된 음
                    if any(abs((b["box"][0] + b["box"][2]) / 2 - nx) < 0.6 * w and
                           abs((b["box"][1] + b["box"][3]) / 2 - ny) < 0.35 * il for b in out):
                        continue
                    if not _ring_all_around(gray, box, il, ys):
                        continue                      # 빈 머리만(검정 머리는 미인식 잉크 찾기가 이미 잘 찾는다)
                    out.append({"kind": "head", "box": box, "line": m.system, "staff_no": e.staff_no,
                                "il": il, "hollow": True, "from_scan": True})
    return out


def attach_to_score(score, blobs, barlines=None):
    """마디 검사용: 각 마디에 {보표: 빠진 머리 수}를 m.unexplained_heads 로 둔다.
    [v7.22] 마디선 자리(barlines: 줄마다 마디 오른쪽 끝 x 목록)가 그 줄 마디 수와 맞으면 마디선으로 나눈다 — 전에는
    '마디 첫 음표'로 나눠, 마디 첫 음을 Audiveris가 통째로 놓치면 그 머리가 앞 마디 것이 되었다(보리밭 5마디 첫
    점2분음표 → 4마디로 들어가 5마디 '빠진 음표'를 못 채움)."""
    res = {}
    by_line = {}
    for m in score.measures:
        if m.elements:
            by_line.setdefault(m.system, []).append(
                (min(e.src_bbox[0] if e.src_bbox else e.src_x for e in m.elements), m))
    for line, lst in by_line.items():
        lst.sort(key=lambda t: t[0])
        bars = sorted((barlines or {}).get(line) or [])
        all_m = [m for m in score.measures if m.system == line]
        use_bars = bool(bars) and len(bars) == len(all_m) and len(all_m) == len(lst)
        for i, (x0, m) in enumerate(lst):
            x1 = lst[i + 1][0] if i + 1 < len(lst) else 10 ** 9
            if use_bars:
                lo_ = bars[i - 1] if i > 0 else -10 ** 9
                hi_ = bars[i] if i + 1 < len(lst) else 10 ** 9
            for b in blobs:
                if b["line"] != line:
                    continue
                bx = (b["box"][0] + b["box"][2]) / 2
                if (lo_ <= bx < hi_) if use_bars else (x0 - b["il"] <= bx < x1 - b["il"]):
                    b["measure"] = m.number
                    if b["kind"] == "head":
                        key = (m.number, b["staff_no"])
                        res[key] = res.get(key, 0) + 1
    for m in score.measures:
        m.unexplained_heads = {sn: c for (num, sn), c in res.items() if num == m.number}
    score.unexplained_heads = res
    return res


def refresh_unexplained(score):
    """[v7.41] 마디마다 '읽지 못한 머리' 수를 지금 표시 목록으로 다시 센다 — 되살리기·화음 채우기로 쓴 머리
    ("done")가 그대로 세어져, 박자 검사가 짧은 성부를 '생략 쉼표'가 아니라 '누락'으로 보던 것(아 목동아 11마디)."""
    res = {}
    for b in getattr(score, "ink_blobs", None) or []:
        if b.get("kind") == "head" and b.get("measure") is not None:
            key = (b["measure"], b.get("staff_no", 1))
            res[key] = res.get(key, 0) + 1
    for m in score.measures:
        m.unexplained_heads = {sn: c for (num, sn), c in res.items() if num == m.number}
    score.unexplained_heads = res
    return res


# --------------------------------------------------------------------- 제안
_STEP = "CDEFGAB"
_DIA_TOP = {"G": 38, "F": 26, "C": 32, "C1": 36, "C2": 34, "C4": 30}


def _stem_dir(gray, box, il):
    """원본에서 머리 옆 기둥 방향: 'up'(오른쪽 위로) | 'down'(왼쪽 아래로) | None."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)          # [v7.21] 편집기에서 만든 머리는 실수 좌표
    H, W = gray.shape[:2]
    L = int(il * 2.2)

    def run(col, ya, yb):
        if col < 0 or col >= W:
            return 0.0
        seg = gray[max(0, ya):min(H, yb), max(0, col - 1):col + 2] < 140
        return float(seg.any(axis=1).mean()) if seg.size else 0.0
    up = max(run(c, y0 - L, y0 + 2) for c in range(x1 - 5, x1 + 3))
    dn = max(run(c, y1 - 2, y1 + L) for c in range(x0 - 3, x0 + 6))
    if max(up, dn) < 0.85:
        return None
    return "up" if up >= dn else "down"


_NAMES = {1: "온", 2: "2분", 4: "4분", 8: "8분", 16: "16분", 32: "32분"}


def _fit_duration(q, hollow, stem):
    """빈 박 q(4분음표 단위)에 맞는 음가 (base, dotted). 빈 머리면 2분·온, 검정이면 4분 이하."""
    cands = [(1, False, 4.0), (2, True, 3.0), (2, False, 2.0)] if hollow else \
        [(4, True, 1.5), (4, False, 1.0), (8, True, 0.75), (8, False, 0.5), (16, False, 0.25)]
    if hollow and stem is not None:
        cands = cands[1:]                                  # 기둥이 있으면 온음표가 아니다
    for base, dot, ql in cands:
        if ql <= q + 1e-6:
            return base, dot
    return cands[-1][0], cands[-1][1]


class _OffsetGray:
    """[v2.40] 페이지 그림(페이지 좌표)을 곡 좌표(y + dy)로 읽게 하는 얇은 감싸개(복사 없음)."""

    def __init__(self, g, dy):
        self.g, self.dy = g, int(round(dy))
        self.shape = (g.shape[0] + self.dy, g.shape[1])

    def __getitem__(self, key):
        ys, xs = key
        if isinstance(ys, slice):
            a = None if ys.start is None else max(0, ys.start - self.dy)
            b = None if ys.stop is None else max(0, ys.stop - self.dy)
            ys = slice(a, b, ys.step)
        else:
            ys = ys - self.dy
        return self.g[ys, xs]


def read_head_at(gray, x, y, staff_ys, il):
    """[v2.40 원본에서 기호 넣기] 원본의 (x, y) 근처 음표 머리를 읽는다(페이지 좌표).
    세로: 오선 칸(줄·사이)에 맞춰 붙이고, 가로: 그 높이 띠에서 잉크가 있는 열의 덩어리(클릭에 가장 가까운).
    빈 머리/검정 머리는 안쪽 채움으로. 반환 ((x0, y0, x1, y1), hollow) 또는 None."""
    H, W = gray.shape[:2]
    s = int(round((y - staff_ys[0]) / (il / 2.0)))
    cy = staff_ys[0] + s * il / 2.0
    hy = 0.42 * il
    ya, yb = int(cy - hy), int(cy + hy) + 1
    xa, xb = int(max(0, x - 1.4 * il)), int(min(W, x + 1.4 * il))
    if ya < 0 or yb > H or xb - xa < 4:
        return None
    band = gray[ya:yb, xa:xb] < 140
    rows = band.mean(axis=1) < 0.85                       # 오선·덧줄처럼 띠를 가로지르는 줄은 뺀다
    band = band[rows] if rows.any() else band
    colf = band.mean(axis=0)
    inked = colf > 0.25
    if not inked.any():
        return None
    # 클릭에 가장 가까운 잉크 열에서 좌우로 이어진 덩어리
    cols = np.nonzero(inked)[0]
    c0 = int(cols[np.argmin(np.abs(cols - (x - xa)))])
    l = c0
    while l - 1 >= 0 and inked[l - 1]:
        l -= 1
    r = c0
    while r + 1 < len(inked) and inked[r + 1]:
        r += 1
    w = r - l + 1
    if w < 0.6 * il:
        return None
    if w > 1.8 * il:                                      # 이웃 머리와 붙어 있으면 클릭 쪽 한 머리 폭만
        hw = 0.65 * il
        mid = min(max(x - xa, l + hw), r - hw)
        l, r = int(mid - hw), int(mid + hw)
    box = (xa + l, int(cy - 0.5 * il), xa + r + 1, int(cy + 0.5 * il))
    ix0, ix1 = int(box[0] + 0.3 * (box[2] - box[0])), int(box[2] - 0.3 * (box[2] - box[0]))
    iy0, iy1 = int(cy - 0.18 * il), int(cy + 0.18 * il) + 1
    inner = gray[iy0:iy1, ix0:ix1] < 140
    on_line = any(abs(cy - ly) < 0.15 * il for ly in staff_ys)
    if on_line and inner.shape[0] > 2:                    # 줄 위 머리는 가운데 줄 행을 빼고 본다
        keep = [i for i in range(inner.shape[0]) if abs(iy0 + i - cy) > 0.1 * il]
        inner = inner[keep] if keep else inner
    hollow = bool(inner.size) and inner.mean() < 0.5
    return box, hollow


def find_head_in_box(gray, box, staff_ys, il, known=()):
    """[v7.21] 붓으로 칠한 상자 안의 음표 머리 하나를 찾는다(페이지 좌표). 오선 칸(줄·사이)마다 read_head_at으로 읽어
    폭이 머리 같고(0.9~1.7칸) 이미 인식된 머리(known: (x, y, w, h))와 겹치지 않는 것 중 잉크가 가장 꽉 찬 것.
    반환 (cx, cy) 또는 None. (보리밭 5·12마디: 덧줄 위 점2분음표를 붓으로 칠하면 '원본 모양 그대로'(꾸밈 모양)만 나와
    음표로 넣을 길이 없었다)"""
    x0, y0, x1, y1 = box
    best = None
    s0 = int(np.floor((y0 - staff_ys[0]) / (il / 2.0))) - 1
    s1 = int(np.ceil((y1 - staff_ys[0]) / (il / 2.0))) + 1
    cx_ = (x0 + x1) / 2.0
    for s_ in range(s0, s1 + 1):
        cy = staff_ys[0] + s_ * il / 2.0
        for xx in (cx_, x0 + 0.6 * il, x1 - 0.6 * il):
            got = read_head_at(gray, xx, cy, staff_ys, il)
            if got is None:
                continue
            (hx0, hy0, hx1, hy1), hollow = got
            w = hx1 - hx0
            if not (0.9 * il <= w <= 1.7 * il) or hx1 < x0 - 0.5 * il or hx0 > x1 + 0.5 * il:
                continue
            hcx, hcy = (hx0 + hx1) / 2.0, (hy0 + hy1) / 2.0
            if any(kx - 2 <= hcx <= kx + kw + 2 and abs(hcy - (ky + kh / 2.0)) <= 0.4 * il for kx, ky, kw, kh in known):
                continue
            ring = gray[int(hy0):int(hy1), int(hx0):int(hx1)] < 140
            fill = float(ring.mean()) if ring.size else 0.0
            # 빈 머리는 테두리만 잉크 — 테두리 비율로 견준다(꽉 찬 머리 ~0.8, 빈 머리 테두리 ~0.45)
            score_ = fill if not hollow else min(1.0, fill * 1.6)
            if score_ < 0.35:
                continue
            if best is None or score_ > best[0]:
                best = (score_, hcx, hcy, hx0, hx1)
    if best is None:
        return None
    # 세로 자리: 고른 머리 폭의 열에서 오선 줄 행을 뺀 잉크 무게중심(반 칸 어긋난 자리도 머리 일부를 덮어 같은 점수가 난다)
    _s, hcx, hcy, hx0, hx1 = best
    H = gray.shape[0]
    ya, yb = int(max(0, hcy - 1.0 * il)), int(min(H, hcy + 1.0 * il))
    sub = gray[ya:yb, int(hx0 + 0.15 * (hx1 - hx0)):int(hx1 - 0.15 * (hx1 - hx0))] < 140
    if sub.size:
        rows = sub.mean(axis=1)
        rows = np.where(rows > 0.92, 0.0, rows)           # 오선·덧줄 행
        if rows.sum() > 0:
            yc = ya + float((rows * np.arange(len(rows))).sum() / rows.sum())
            k = int(round((yc - staff_ys[0]) / (il / 2.0)))
            hcy = staff_ys[0] + k * il / 2.0
    return (hcx, hcy)


def make_suggestions(score, blobs, img_bgr, staff_groups, scale=1.0, y_off=0.0):
    """빠진 머리마다 넣을 음표 하나를 제안한다. 반환: [{"measure": 번호, "element": Element,
    "chord_with": Element|None, "blob": blob, "text": 설명}]"""
    from score.model import Element, _alter_map
    from score.musicxml import measure_anchors, _slots, _place_voices, DIVISIONS
    from score import editing as ed
    gray = _gray(img_bgr, scale)
    if y_off:
        gray = _OffsetGray(gray, y_off)                   # [v2.40] 곡 좌표로 읽기(여러 페이지)
    mby = {m.number: m for m in score.measures}
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    out = []
    for b in blobs:
        if b["kind"] != "head" or b.get("measure") not in mby:
            continue
        m = mby[b["measure"]]
        sn, il = b["staff_no"], b["il"]
        x0, y0, x1, y1 = b["box"]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        grp = (staff_groups or {}).get(m.system)
        if not grp or sn - 1 >= len(grp):
            continue
        # 음자리표: 줄 머리 → 이 줄에서 cx 앞에 있는 clef_change
        cl = staff_clefs.get(m.system) or []
        clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
        for mm in sorted(score.measures, key=lambda q: q.number):
            if mm.system != m.system or mm.number > m.number:
                continue
            for e in sorted(mm.elements, key=lambda e: e.src_x):
                if e.staff_no == sn and e.clef_change and (mm.number < m.number or e.src_x <= cx):
                    clef = e.clef_change
        top = grp[sn - 1][0]
        sp = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
        # [v6.30] 작은 머리 + 바로 오른쪽(2.2칸 안)에 보통 음표 = 앞꾸밈음 — 화음·새 음으로 넣지 않는다
        # (편수대엽: 꾸밈음 셋이 '화음에 추가'로 들어갔다). 꾸밈음은 뒤의 꾸밈음 찾기가 맡는다.
        if (y1 - y0) < 0.8 * sp and any(
                e.staff_no == sn and e.kind == "note" and not e.is_grace and e.src_bbox
                and 0 < e.src_bbox[0] - x1 <= 2.2 * sp
                and e.src_bbox[3] >= 0.85 * sp for e in m.elements) \
                and not any(e.staff_no == sn and e.src_bbox and e.src_bbox[0] < x1 and e.src_bbox[0] + e.src_bbox[2] > x0
                            and not e.is_grace for e in m.elements):
            # (같은 x에 다른 음표가 겹쳐 있으면 화음 자리 — 뭉게구름 7마디: 두 성부가 겹쳐 머리가 작게 잡힘)
            continue
        steps = int(round((cy - top) / (sp / 2.0)))
        dia = _DIA_TOP.get(clef, 38) - steps
        step, octave = _STEP[dia % 7], dia // 7
        alter = _alter_map(score.key_at(m.number)).get(step, 0)
        cap = int(round(ed._capacity_of(score, m) * DIVISIONS))
        anchors = measure_anchors(m.elements, cap)
        near = [a for a in anchors if abs(a["x"] - x0) <= 1.3 * max(a["w"], x1 - x0)]
        if not near:
            # [v6.71] 마디 맨 끝(마지막 음 뒤)의 빠진 머리 — Audiveris가 박자를 넘친다고 버린 음(성가 469번 1·3·5마디
            # 끝 16분음표: 원본 마디가 4.5박). 원본 꼬리·빔 수로 길이를 정해 맨 뒤에 '제안 음표'로 둔다.
            tail = _tail_suggestion(score, m, b, gray, sn, il, step, octave, alter, cap)
            if tail is not None:
                out.append(tail)
            continue
        onset = min(near, key=lambda a: abs(a["x"] - x0))["on"]
        # 1도·2도로 옆에 비켜 찍힌 머리: 바로 왼쪽(2.6칸 안)에 같은·이웃 높이 음이 있으면 그 음의 박
        # ("교회" 9마디 왼손: 8분음표 E3 오른쪽에 붙은 2분음표 E3)
        side = [e for e in m.elements if e.staff_no == sn and e.kind == "note" and e.src_bbox
                and 0 < x0 - e.src_bbox[0] <= 2.6 * il
                and abs((e.src_bbox[1] + e.src_bbox[3] / 2.0) - cy) <= 0.6 * il]
        if side:
            nb = max(side, key=lambda e: e.src_bbox[0])
            na = [a for a in anchors if abs(a["x"] - nb.src_x) <= 1.3 * max(a["w"], 20)]
            if na:
                onset = min(na, key=lambda a: abs(a["x"] - nb.src_x))["on"]
        voices = {}
        for e in m.elements:
            if e.staff_no == sn and not getattr(e, "suggested", False):
                voices.setdefault(e.voice_no, []).append(e)
        vv = {v: _slots(es) for v, es in voices.items()}
        _place_voices(vv, cap, anchors)
        stem = _stem_dir(gray, b["box"], il)
        # 이 보표의 '다음 박'(성부 번호와 무관 — Audiveris가 성부를 섞어 매겨도): 각 음의 x를 기준
        # 박 위치에 맞춰 본 시작점 중 onset 다음 것
        on_by_x = []
        for e in m.elements:
            if e.staff_no != sn or e.is_grace or getattr(e, "suggested", False):
                continue
            nn = [a for a in anchors if abs(a["x"] - e.src_x) <= 1.3 * max(a["w"], 20)]
            if nn:
                on_by_x.append(min(nn, key=lambda a: abs(a["x"] - e.src_x))["on"])
        next_on = min([o for o in on_by_x if o > onset] + [cap])

        def _mean(v):
            ds = [e.octave * 7 + _STEP.index(e.step) for s in vv[v] for e in s["els"]
                  if e.kind == "note" and e.step]
            return sum(ds) / len(ds) if ds else -99
        order = sorted(vv, key=lambda v: -_mean(v))      # 높은 성부부터
        pref = list(reversed(order)) if stem == "down" else order
        if stem in ("up", "down"):
            # [v2.40] 원본 기둥 방향이 같은 성부가 먼저(원본이 정한다) — 평균 음높이는 그다음.
            # ("교회" 9마디 오른손: 위 기둥 G♯4는 위 기둥 성부(B4…)로, 아래 기둥 성부(F♯4 점4분)가 아니라)
            def _match(v):
                ds = [getattr(e, "stem_dir_img", None) for s_ in vv[v] for e in s_["els"] if e.kind == "note"]
                ds = [d for d in ds if d]
                return 0 if ds and sum(1 for d in ds if d == stem) * 2 >= len(ds) else 1
            pref = sorted(pref, key=lambda v: (_match(v), pref.index(v)))
        choice = None
        for v in pref:                                   # ① 그 박이 비어 있는 성부 → 새 음
            sl = [s for s in vv[v] if not s["grace"]]
            if any(s["on"] <= onset < s["on"] + s["dur"] for s in sl):
                continue
            nxt = min([s["on"] for s in sl if s["on"] > onset] + [cap, next_on])
            if nxt - onset > 0:
                choice = ("new", v, nxt - onset)
                break
        if choice is None and not vv:
            choice = ("new", 1 if sn == 1 else 5, next_on - onset)
        if choice is None:                               # ② 같은 박에 음이 있으면 화음 구성음으로
            for v in pref:
                hit = [s for s in vv[v] if s["on"] == onset and not s["grace"]
                       and s["els"][0].kind == "note"]
                if hit:
                    rep_dir = getattr(hit[0]["els"][0], "stem_dir_img", None)
                    if stem and rep_dir and stem != rep_dir:
                        # [v2.01] 기둥이 그 음과 반대 방향이면 화음이 아니라 다른 성부다("교회" 18마디 오른손:
                        # 위로 기둥인 G♯4 4분음표 + 아래로 기둥인 F♯4·E4 8분음표)
                        newv = max(vv) + 1
                        q_ = 2 if b["hollow"] else 1
                        dur_ = min(q_ * DIVISIONS, cap - onset)
                        choice = ("new", newv, dur_)
                    else:
                        choice = ("chord", v, hit[0])
                    break
        if choice is None:
            continue
        if choice[0] == "new":
            _k, v, gap = choice
            base, dotted = _fit_duration(gap / DIVISIONS, b["hollow"], stem)
            el = Element(kind="note", duration_base=base, dotted=dotted, step=step, octave=octave,
                         alter=alter, src_bbox=(x0, y0, x1 - x0, y1 - y0), src_x=x0,
                         staff_no=sn, voice_no=v, synthetic=True)
            chord_with = None
        else:
            _k, v, s = choice
            rep = s["els"][0]
            el = Element(kind="note", duration_base=rep.duration_base, dotted=rep.dotted,
                         double_dot=rep.double_dot, step=step, octave=octave, alter=alter,
                         src_bbox=(x0, y0, x1 - x0, y1 - y0), src_x=rep.src_x, staff_no=sn,
                         voice_no=v, beam_group=rep.beam_group, synthetic=True,
                         in_triplet=rep.in_triplet, tup_actual=rep.tup_actual, tup_normal=rep.tup_normal)
            chord_with = rep
        el.suggested = True
        if stem in ("up", "down"):
            el.stem_dir_img = stem                       # [v2.40] 원본에서 읽은 기둥 방향 그대로
        acc = {1: "♯", -1: "♭"}.get(alter, "")
        text = (f"{m.number}마디 {onset / DIVISIONS + 1:g}박 · {step}{acc}{octave} "
                f"{'점' if el.dotted else ''}{_NAMES.get(el.duration_base, '')}음표"
                + (" (화음에 추가)" if chord_with is not None else ""))
        out.append({"measure": m.number, "element": el, "chord_with": chord_with, "blob": b,
                    "text": text})
    return out


def _tail_suggestion(score, m, b, gray, sn, il, step, octave, alter, cap):
    from score.model import Element
    from score.musicxml import DIVISIONS
    x0, y0, x1, y1 = b["box"]
    mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace and e.src_bbox]
    if not mine:
        return None
    # [v8.20] 그 자리에 이미 음표 머리가 있으면(어느 보표 것이든) 제안하지 않는다 — 있는 음을 '빠진 음'으로 다시
    # 제안해 주황 원이 겹쳐 떴다(첫눈 오는 날 만나자 25마디 끝 E♭)
    cxb, cyb = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    if any(e.kind == "note" and e.src_bbox and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cxb) < 0.6 * il
           and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cyb) < 0.6 * il for e in m.elements):
        return None
    last_r = max(e.src_bbox[0] + e.src_bbox[2] for e in mine)
    if x0 <= last_r:
        return None
    # 끝 음 뒤의 빠진 머리들: 끝 음에서 3.5칸 안에서 시작해 머리끼리 3.5칸 안으로 이어진 한 줄기만.
    # [v6.72] 둘 이상이어도(성가 079번 9·10마디: 원본이 박자보다 긴 자유 마디라 Audiveris가 끝의 음 여럿을 버림)
    # 줄기 전체가 이어져 있으면 받는다. 줄기 밖에 떨어진 머리가 있으면(마디선이 빠져 합쳐진 마디 등) 제안하지 않는다.
    trail = sorted([q for q in (getattr(score, "ink_blobs", None) or []) if q.get("kind") == "head"
                    and q.get("measure") == m.number and q.get("staff_no") == sn and q["box"][0] > last_r]
                   + ([b] if b.get("kind") != "head" else []), key=lambda q: q["box"][0])
    if not any(q is b for q in trail):
        # [v7.21] 편집기에서 원본을 읽어 새로 만든 머리(붓·두 번 클릭) — 같은 자리 표시와 바꿔 넣거나 더한다
        same = [i for i, q in enumerate(trail) if abs(q["box"][0] - x0) <= 0.5 * il and abs(q["box"][1] - y0) <= 0.5 * il]
        if same:
            trail[same[0]] = b
        elif b["box"][0] > last_r:
            trail = sorted(trail + [b], key=lambda q: q["box"][0])
    # [v7.21] 끝 음과의 첫 틈: 3.5칸 또는 이 마디 음표 사이 가장 넓은 틈의 1.3배(가사가 넓어 음표 간격이 큰 마디 —
    # 성가 469번 5마디: 끝 음과 빠진 16분음표 사이 3.9칸, 그 마디 음표 사이 틈 3.4~3.9칸이라 1·3마디와 달리 제안이 없었다)
    _xs = sorted((e.src_bbox[0], e.src_bbox[0] + e.src_bbox[2]) for e in mine)
    _gaps = [b_[0] - a_[1] for a_, b_ in zip(_xs, _xs[1:]) if b_[0] - a_[1] > 0]
    first_lim = max(3.5 * il, 1.3 * max(_gaps)) if _gaps else 3.5 * il
    first_lim = min(first_lim, 6.0 * il)
    chain, edge = [], last_r
    for q in trail:
        if q["box"][0] - edge > (first_lim if not chain and not b.get("_refit") else 8.0 * il):   # 머리끼리는 가사 폭만큼 벌어질 수 있다(8칸)
            break
        chain.append(q)
        edge = max(edge, q["box"][2])
    if not any(q is b for q in chain) or len(chain) != len(trail) or len(chain) > 10:
        return None
    # [v6.73] 머리 여럿인 줄기는 줄 끝 마디에서만(079번 꼴). 줄 가운데 마디의 여러 머리는 다른 성부·놓친 마디선일 수 있어
    # 예전처럼 '빠진 머리'(주황 점선)로만 남긴다(천 개의 바람 14마디에 엉뚱한 '마디 끝' 제안 넷)
    if len(chain) > 1 and not b.get("_refit") \
            and any(q.system == m.system and q.number > m.number for q in score.measures):
        return None
    if len({e.voice_no for e in mine}) > 1:
        return None
    stem = _stem_dir(gray, b["box"], il)
    if stem is None:
        return None
    H, W = gray.shape[:2]
    # 기둥 자리: 위 기둥은 머리 오른쪽, 아래 기둥은 머리 왼쪽 — 잉크가 이어지는 끝까지
    best = None
    cols = range(int(x1) - 5, int(x1) + 3) if stem == "up" else range(int(x0) - 3, int(x0) + 6)
    for c in cols:
        if not (0 <= c < W):
            continue
        y = int(y0) if stem == "up" else int(y1)
        dy_ = -1 if stem == "up" else 1
        n = 0
        while 0 <= y < H and (gray[y, max(0, c - 1):c + 2] < 140).any():
            y += dy_
            n += 1
        if best is None or n > best[1]:
            best = (c, n, y)
    if best is None or best[1] < 1.8 * il:
        return None
    sx, _n, tip = best
    cy = (y0 + y1) / 2.0
    probe = Element(kind="note", duration_base=4, dotted=False, src_bbox=(x0, y0, x1 - x0, y1 - y0), src_x=x0, staff_no=sn)
    probe.src_stem = (float(sx), float(min(tip, cy)), float(max(tip, cy)))
    n_flag = _flag_strokes(gray, probe, il)
    n_beam = _beam_at_stem(gray, probe, il) or 0
    n_fl = max(n_flag, n_beam)
    base = 2 if b.get("hollow") else min(64, 4 * (2 ** int(n_fl)))
    v = min((e.voice_no for e in mine), key=lambda q: [e.voice_no for e in mine].count(q) * -1)
    el = Element(kind="note", duration_base=base, dotted=False, step=step, octave=octave, alter=alter,
                 src_bbox=(x0, y0, x1 - x0, y1 - y0), src_x=x0, staff_no=sn, voice_no=v, synthetic=True)
    el.suggested = True
    el.stem_dir_img = stem
    el._tail_beamed = bool(n_beam)                  # 빔 첫머리는 꼬리처럼도 보인다 — 빔이 보이면 빔(이웃끼리만 묶는다)
    acc = {1: "♯", -1: "♭"}.get(alter, "")
    tot = m.quarter_sum(cap / DIVISIONS)
    text = (f"{m.number}마디 끝 · {step}{acc}{octave} {_NAMES.get(base, '')}음표"
            + (" (원본 마디가 박자보다 깁니다)" if tot + 4.0 / base > cap / DIVISIONS + 0.01 else ""))
    return {"measure": m.number, "element": el, "chord_with": None, "blob": b, "text": text,
            "tail_run": len(chain)}


def _few_key_signs(gray, ys, il, x0, x1, old, new):
    """[v9.72] 마디선과 첫 음 사이의 임시표가 하나둘뿐인 조바꿈(노래로 배우는 음악사 74마디: ♯ 하나) — 새 조표의 기호가 제 높이에
    찍혀 있는지 글꼴 모양으로 확인한다."""
    from . import brush
    if not new or abs(new) > 2 or (old and (old > 0) == (new > 0) and abs(old) >= abs(new)):
        return False
    H, W = gray.shape[:2]
    y0, y1 = int(max(0, ys[0] - 2.2 * il)), int(min(H, ys[4] + 0.8 * il))
    reg = (gray[y0:y1, max(0, x0):min(W, x1)] < 140).astype(np.uint8)
    if reg.shape[1] < 0.7 * il:
        return False
    wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((1, max(5, int(1.2 * il))), np.uint8))
    r = cv2.morphologyEx(reg & (1 - wide), cv2.MORPH_CLOSE, np.ones((max(3, int(0.25 * il)), 1), np.uint8))
    n, _l, st, _c = _ccs(r, 8)
    kind = "sharp" if new > 0 else "flat"
    want = ([0.0, 1.5] if new > 0 else [2.0, 0.5])[:abs(new)]      # 높은음자리표의 F5·C5 / B4·E5 — 맨 윗줄에서 아래로 몇 칸
    hit = 0
    for j in range(1, n):
        x, y, w, h = (int(v) for v in st[j][:4])
        if not (0.5 * il <= w <= 1.35 * il and 1.7 * il <= h <= 3.3 * il):
            continue
        sc = brush.match_templates(reg[y:y + h, x:x + w].astype(bool), il)
        o = max([v for k_, v in sc.items() if k_ != kind] or [0.0])
        cy = (y + h / 2.0 + y0 - ys[0]) / il + (0.5 if kind == "flat" else 0.0)
        if sc.get(kind, 0.0) >= 0.8 and sc[kind] > o and min(abs(cy - t) for t in want) < 0.45:
            hit += 1
    return hit == abs(new)


def fix_midline_key(score, gray, staff_groups):
    """[v6.71] 줄 가운데에서 바뀐 조표를 Audiveris가 못 읽고 다음 줄 첫 마디에서야 바꾼 경우(성가 469번: 겹세로줄 뒤
    ♮♮·♯♯ → 9마디가 아니라 10마디에 바뀜) — 앞 줄에 겹세로줄로 끝나는 마디가 있고, 그 뒤 마디의 첫 음 앞에
    (마디선과 첫 음 사이 1.6칸 넘게) 임시표 모양 잉크가 있으면 조표 바뀜을 그 마디로 옮긴다. 반환: 옮긴 마디 번호 목록."""
    moved = []
    ms = sorted(score.measures, key=lambda q: q.number)
    for i, m in enumerate(ms):
        if m.key_change is None or not m.first_in_system or i == 0:
            continue
        prev_line = [q for q in ms if q.system == ms[i - 1].system]
        for k, q in enumerate(prev_line[:-1]):
            if q.end_barline not in ("double", "final", "repeat_end"):
                continue
            nx = prev_line[k + 1]
            if nx.key_change is not None:
                continue
            b = getattr(nx, "_src_bounds", None)
            grp = (staff_groups or {}).get(nx.system) or []
            notes_ = [e for e in nx.elements if e.src_bbox and not e.is_grace]
            if not b or not grp or not notes_:
                continue
            ys = grp[0]
            il = (ys[4] - ys[0]) / 4.0
            first_x = min(e.src_bbox[0] for e in notes_)
            if first_x - b[0] < 1.6 * il:
                continue
            x0_, x1_ = int(b[0] + 0.3 * il), int(first_x - 0.3 * il)
            sub = (gray[int(ys[0] - 0.8 * il):int(ys[4] + 0.5 * il), x0_:x1_] < 140).astype(np.uint8)
            if sub.size == 0:
                continue
            lines = cv2.morphologyEx(sub, cv2.MORPH_OPEN,
                                     cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(1.2 * il)), 1)))
            sub = sub & (1 - lines)
            n, _l, st, _c = _ccs(sub, 8)
            # 오선을 지우면 조표 기호가 토막 나므로, 폭 0.5~1.2칸·높이 0.75칸 이상인 토막 셋 이상
            acc = [j for j in range(1, n) if st[j][3] >= 0.75 * il and 0.5 * il <= st[j][2] <= 1.2 * il]
            if len(acc) >= 3 or _few_key_signs(gray, ys, il, x0_, x1_, score.key_at(q.number), m.key_change):
                old_ = score.key_at(q.number)
                nx.key_change = m.key_change
                m.key_change = None
                # [v9.72] 옮긴 마디부터 줄 끝까지의 음을 새 조표로 읽는다(임시표가 붙은 음과 그 뒤의 같은 음은 그대로)
                from score.model import _alter_map
                a0, a1 = _alter_map(old_), _alter_map(nx.key_change)
                for mm in prev_line[k + 1:]:
                    seen = set()
                    for e in sorted((t for t in mm.elements if t.kind == "note" and t.src_x is not None), key=lambda t: t.src_x):
                        key_ = (e.staff_no, e.step, e.octave)
                        if e.accidental:
                            seen.add(key_)
                        elif key_ not in seen and (e.alter or 0) == a0.get(e.step, 0):
                            e.alter = a1.get(e.step, 0)
                moved.append(nx.number)
                break
    return moved


def fix_tail_double_dots(score, blobs, gray):
    """[v6.71] 마디 끝에 읽히지 않은 머리가 남았는데 마디가 '맞음'인 경우 — Audiveris가 '점 + 붙임줄 시작'을 겹점으로
    읽어 빠진 끝 음 자리를 채운 것(성가 469번 9마디: D4.~D8. … E16을 D4..~ … 로). 원본에 점이 하나뿐이면 점 하나로
    되돌린다(그러면 끝 음 제안이 마디를 정확히 채워 자동으로 들어간다). 반환: 고친 마디 번호들."""
    H, W = gray.shape[:2]
    fixed = []
    for m in score.measures:
        tails = [b for b in blobs if b.get("kind") == "head" and b.get("measure") == m.number]
        if not tails:
            continue
        for b in tails:
            sn, il = b.get("staff_no"), b.get("il") or 20.0
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace and e.src_bbox]
            if not mine or b["box"][0] <= max(e.src_bbox[0] + e.src_bbox[2] for e in mine):
                continue
            for e in mine:
                if not getattr(e, "double_dot", False):
                    continue
                x, y, w, h = e.src_bbox
                cy = y + h / 2.0
                xa, xb = int(x + w + 0.1 * il), int(min(W, x + w + 1.3 * il))
                ya, yb = int(max(0, cy - 0.75 * il)), int(min(H, cy + 0.45 * il))
                if xb - xa < 3 or yb - ya < 3:
                    continue
                reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                n, _l, st, _c = _ccs(reg, 8)
                dots = sum(1 for j in range(1, n) if 0.15 * il <= st[j][2] <= 0.6 * il
                           and 0.15 * il <= st[j][3] <= 0.6 * il and abs(st[j][2] - st[j][3]) <= 0.3 * il)
                if dots == 1:
                    e.double_dot = False
                    fixed.append(m.number)
    return fixed


def accept_suggestion(score, sug):
    """제안 하나를 악보에 넣는다. 넣은 Element를 돌려준다."""
    m = next(mm for mm in score.measures if mm.number == sug["measure"])
    el = sug["element"]
    el.suggested = False
    if sug.get("kind") == "grace":                  # [v1.43] 꾸밈음: 본음 앞에 넣고(박자 없음) 이음줄
        m.elements.append(el)
        main = sug.get("main")
        if sug.get("slur") and main is not None and main in m.elements:
            from score.model import Arc
            arc_ = Arc(start=el, stop=main, kind="slur", above=not sug.get("slur_below"))
            if sug.get("slur_curve"):
                arc_.src_curve = tuple(sug["slur_curve"])         # [v2.30] 원본 곡선
            score.arcs.append(arc_)
            el.slur_start, main.slur_stop = True, True
        sugs = getattr(score, "suggestions", None) or []
        if sug in sugs:
            sugs.remove(sug)
        return el
    cw = sug.get("chord_with")
    if cw is not None and cw in m.elements:
        if cw.chord_group == -1:
            cw.chord_group = max((e.chord_group for e in m.elements), default=-1) + 1
        el.chord_group = cw.chord_group
    m.elements.append(el)
    uh = getattr(m, "unexplained_heads", None) or {}
    if uh.get(el.staff_no):                           # 이 보표의 '빠진 머리'를 하나 지운다
        uh[el.staff_no] -= 1
        if uh[el.staff_no] <= 0:
            uh.pop(el.staff_no)
    from score import editing as ed
    ed.repair_voices(score, m)                        # 넣은 뒤 성부가 섞여 있으면 다시 나눠 본다
    sugs = getattr(score, "suggestions", None) or []
    if sug in sugs:
        sugs.remove(sug)
    return el


def dismiss_suggestion(score, sug):
    sugs = getattr(score, "suggestions", None) or []
    if sug in sugs:
        sugs.remove(sug)


def auto_apply_measure(score, number):
    """[v2.11] 편집으로 한 마디가 바뀐 뒤, 그 마디에 남은 제안 음표를 다시 넣어 본다(정상이 되면 둔다).
    예: 붙임줄을 잘못 읽은 쉼표를 지우면 그 때문에 막혀 있던 빠진 음이 들어간다."""
    keep = [q for q in (getattr(score, "suggestions", None) or []) if q["measure"] != number]
    mine = [q for q in (getattr(score, "suggestions", None) or []) if q["measure"] == number]
    if not mine:
        return []
    score.suggestions = mine
    done = auto_apply(score)
    score.suggestions = keep + [q for q in (score.suggestions or []) if q not in keep]
    return done


def _beam_tail(m, added):
    """[v6.72] 끝 줄기로 넣은 음 가운데 빔이 보인(꼬리 없는) 8분·16분음표가 이웃해 있으면 한 빔으로 묶는다."""
    seq = sorted([e for e in added if e in m.elements], key=lambda e: e.src_x)
    nxt = max([e.beam_group for e in m.elements if e.beam_group is not None and e.beam_group >= 0] + [0]) + 1
    run = []
    for e in seq + [None]:
        if e is not None and getattr(e, "_tail_beamed", False) and e.duration_base >= 8:
            run.append(e)
            continue
        if len(run) >= 2:
            for q in run:
                q.beam_group = nxt
            nxt += 1
        run = []


def auto_apply(score):
    """[v1.41 자동 보완 — 실사용 요청] 마디마다 그 마디의 제안을 '함께' 넣어 보고, 마디 검사가
    정상이 되면 그대로 두고(자동으로 넣음), 아니면 되돌려 제안으로 남긴다. 넣은 제안 목록을 돌려준다."""
    from score import editing as ed
    sugs = [q for q in (getattr(score, "suggestions", None) or []) if q.get("kind") != "grace"]
    by_m = {}
    for q in sugs:
        by_m.setdefault(q["measure"], []).append(q)
    applied = []
    good = ("ok", "anacrusis", "time_change")
    run_done = set()
    for num, qs in sorted(by_m.items(), key=lambda kv: kv[0]):
        m = next((mm for mm in score.measures if mm.number == num), None)
        if m is None:
            continue
        # [v2.01] 이미 정상인 마디(화음 구성음·다른 성부 음이 빠진 경우)도 넣어 보고, 넣은 뒤에도 정상이면 둔다
        saved = {id(e): (e.voice_no, e.chord_group) for e in m.elements}
        saved_uh = dict(getattr(m, "unexplained_heads", None) or {})
        pre_st = ed.validate(score).get(num, ("",))[0]
        added = [accept_suggestion(score, q) for q in qs]
        st_ = ed.validate(score).get(num, ("",))[0]
        # [v6.72] 마디 끝에 이어진 빠진 음 여럿(둘 이상, 모두 끝 줄기) — 원본 마디가 박자보다 긴 자유 마디라
        # 넣어도 '정상'이 될 수 없다. 원본 잉크(머리·기둥·꼬리)로 길이를 정했으니 그대로 넣는다(성가 079번).
        # 원본 마디가 박자보다 길다는 증거가 있을 때만: 넣기 전부터 넘친 마디이거나, 바로 앞 마디를 같은 식으로
        # 넣었을 때(자유 마디가 이어짐 — 079번 9·10마디). 그 밖에 넘치게 되면 머리를 잘못 센 것(첫사랑 25마디·금빛 14마디)
        run_ok = len(qs) >= 2 and all((q.get("tail_run") or 0) == len(qs) for q in qs) \
            and (pre_st == "over" or (num - 1) in run_done) \
            and not any(q.system == m.system and q.number > m.number for q in score.measures)   # 줄 끝 마디만
        if st_ in good or run_ok:
            for el in added:
                el.auto_added = True
            if run_ok:
                _beam_tail(m, added)
                run_done.add(num)
            applied.extend(qs)
            continue
        for el in added:                         # 되돌리기
            if el in m.elements:
                m.elements.remove(el)
            el.suggested = True
        score.suggestions = [q for q in (score.suggestions or []) if q not in qs]
        for e in m.elements:
            if id(e) in saved:
                e.voice_no, e.chord_group = saved[id(e)]
        m.unexplained_heads = saved_uh
        score.suggestions.extend(qs)
    return applied


def recover_slurs(score, omr_path, staff_groups, min_grade=0.5):
    """[v1.42 빠진 이음줄 되살리기 — 실사용] Audiveris가 이음줄을 '인식은 했지만' 음표에 잇지 않아 음악에서
    빠진 경우("교회" 14마디 왼손: 0.585·0.374 두 조각). 편집 악보의 어느 이음줄·붙임줄에도 쓰이지 않은
    slur inter를 이웃 조각끼리 합치고, 가장 높은 신뢰도가 min_grade 이상이며 양 끝이 같은 보표의 음표
    머리에 닿으면 그 두 음 사이에 이음줄을 넣는다. 넣은 개수를 돌려준다."""
    from score.model import Arc
    if not omr_path or not staff_groups:
        return 0
    root = _sheet_root(omr_path, getattr(score, "_omr_sheet", 1))
    pieces = []
    for sl in root.iter("slur"):
        b = sl.find("bounds")
        if b is None or sl.get("grade") is None:
            continue
        x, y, w, h = (float(b.get(k)) for k in ("x", "y", "w", "h"))
        cv_ = sl.find("curve")
        curve = None
        if cv_ is not None:
            try:
                curve = tuple(float(cv_.get(k)) for k in ("x1", "y1", "ctrlx1", "ctrly1", "ctrlx2", "ctrly2", "x2", "y2"))
            except (TypeError, ValueError):
                curve = None
        pieces.append({"x0": x, "x1": x + w, "y": y + h / 2.0, "h": h, "g": float(sl.get("grade")),
                       "above": (sl.get("shape") or "").endswith("ABOVE"), "curve": curve, "n": 1})
    # 줄·보표: 조각 가운데 높이가 가장 가까운 보표
    def staff_of(p):
        best = None
        for line, grp in staff_groups.items():
            for i, ys in enumerate(grp):
                il = (ys[4] - ys[0]) / 4.0
                d = 0 if ys[0] <= p["y"] <= ys[4] else min(abs(p["y"] - ys[0]), abs(p["y"] - ys[4]))
                if d <= 4 * il and (best is None or d < best[0]):
                    best = (d, line, i + 1, il)
        return best
    for p in pieces:
        st = staff_of(p)
        p["line"], p["sn"], p["il"] = (st[1], st[2], st[3]) if st else (None, None, None)
        if st and p["h"] > 3.0 * st[3]:
            p["line"] = None        # 3칸보다 높은 곡선은 보표를 건너는 이음줄 — 한 보표에 잇지 않는다("교회" 3마디)
    notes = {}
    for m in score.measures:
        for e in m.elements:
            if e.kind == "note" and e.src_bbox and not e.is_grace:
                notes.setdefault((m.system, e.staff_no), []).append(e)

    def cx(e):
        return e.src_bbox[0] + e.src_bbox[2] / 2.0
    used = []
    for a in score.arcs:
        used.append((cx(a.start), cx(a.stop), a.start.staff_no))
    # 이미 쓰인 조각(편집 악보의 이음줄·붙임줄이 그 가로 범위를 잇고 있음)은 먼저 뺀다 — 합친 뒤에 보면
    # 이어진 붙임줄 둘(B3→B3→B3)이 긴 곡선 하나처럼 보여 다시 넣게 된다("교회" 9마디 왼손)
    def _used(p):
        il_ = p["il"] or 20.0
        return any(us == p["sn"] and u0 <= p["x0"] + 1.5 * il_ and u1 >= p["x1"] - 1.5 * il_
                   and u1 - u0 <= (p["x1"] - p["x0"]) + 4 * il_ for u0, u1, us in used)
    # 이웃 조각 합치기(같은 보표, 가로 틈 1.5칸 이하)
    pieces = sorted((p for p in pieces if p["line"] is not None and not _used(p)),
                    key=lambda p: (p["line"], p["sn"], p["x0"]))
    groups = []
    for p in pieces:
        g = groups[-1] if groups else None
        if g and g["line"] == p["line"] and g["sn"] == p["sn"] and p["x0"] - g["x1"] <= 1.5 * p["il"] \
                and g["above"] == p["above"]:
            g["x1"] = max(g["x1"], p["x1"])
            g["g"] = max(g["g"], p["g"])
            g["n"] = g.get("n", 1) + 1
        else:
            groups.append(dict(p))
    added = 0
    for g in groups:
        if g["g"] < min_grade:
            continue
        il = g["il"]
        cands = notes.get((g["line"], g["sn"]), [])
        left = [e for e in cands if g["x0"] - 1.5 * il <= cx(e) <= g["x0"] + 1.2 * il]
        right = [e for e in cands if g["x1"] - 1.2 * il <= cx(e) <= g["x1"] + 1.5 * il]
        if not left or not right:
            continue
        a = min(left, key=lambda e: abs(cx(e) - g["x0"]))
        b = min(right, key=lambda e: abs(cx(e) - g["x1"]))
        if a is b or cx(b) <= cx(a):
            continue
        # 이미 이 구간을 잇는 이음줄·붙임줄이 있으면 '쓰인' 조각
        if any(us == g["sn"] and abs(u0 - cx(a)) <= 1.5 * il and abs(u1 - cx(b)) <= 1.5 * il
               for u0, u1, us in used):
            continue
        same = (a.step, a.octave) == (b.step, b.octave)
        kind = "tie" if same else "slur"
        arc_ = Arc(start=a, stop=b, kind=kind, above=g["above"])
        arc_.src_above = bool(g["above"])
        if g.get("n", 1) == 1 and g.get("curve"):
            arc_.src_curve = g["curve"]              # [v2.30] 한 조각이면 원본 곡선 그대로
        score.arcs.append(arc_)
        if kind == "tie":
            a.tie_start, b.tie_stop = True, True
        else:
            a.slur_start, b.slur_stop = True, True
        used.append((cx(a), cx(b), g["sn"]))
        added += 1
    return added


def assign_stem_dirs(score, img_bgr, staff_groups, scale=1.0):
    """[v1.43] 음표마다 원본 그림의 기둥 방향(e.stem_dir_img = 'up'|'down'|None)을 적어 둔다
    (마디 검사의 '같은 방향 기둥' 규칙에 쓴다)."""
    if img_bgr is None or not staff_groups:
        return
    gray = _gray(img_bgr, scale)
    for m in score.measures:
        grp = staff_groups.get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or not e.src_bbox or e.duration_base == 1 or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            x, y, w, h = e.src_bbox
            e.stem_dir_img = _stem_dir(gray, (int(x), int(y), int(x + w), int(y + h)), il)
        # [v4.81] 두 성부가 머리 하나를 함께 쓰는 음(같은 자리, 기둥은 위·아래로 하나씩 — 뭉게구름 4마디):
        # 그림으로는 두 기둥이 다 보여 둘 다 같은 방향이 된다 → Audiveris가 적은 각자의 기둥 위치로 정한다
        ns = [e for e in m.elements if e.kind == "note" and e.src_bbox and getattr(e, "src_stem", None)]
        for i, a in enumerate(ns):
            for b in ns[i + 1:]:
                if a.staff_no == b.staff_no and a.voice_no != b.voice_no \
                        and abs(a.src_bbox[0] - b.src_bbox[0]) <= 3 and abs(a.src_bbox[1] - b.src_bbox[1]) <= 3:
                    for q in (a, b):
                        cy = q.src_bbox[1] + q.src_bbox[3] / 2.0
                        q.stem_dir_img = "up" if (cy - q.src_stem[1]) > (q.src_stem[2] - cy) else "down"


def find_graces(score, img_bgr, staff_groups, omr_path=None, scale=1.0, _dbg=None):
    """[v1.43 앞꾸밈음 찾기] Audiveris는 꾸밈음(작은 음표)을 읽지 못한다("교회" 1·2·13·15마디). 음표마다
    바로 왼쪽(0.3~3.4칸)의 원본 그림에서, 오선·세로선을 지운 뒤 남는 '작은 검정 타원'(보통 머리보다 작음)
    중 인식된 음이 아니고 오른쪽 끝에서 기둥이 위로 올라가는 것을 꾸밈음으로 본다(♭은 기둥이 왼쪽이라
    제외). 반환: 제안 목록(kind="grace") — 클릭하면 본음 앞에 8분 꾸밈음(+이음줄)으로 들어간다."""
    from score.model import Element, _alter_map
    if img_bgr is None or not staff_groups:
        return []
    gray = _gray(img_bgr, scale)
    H, W = gray.shape[:2]
    slur_boxes, sym_boxes = [], []
    if omr_path:
        try:
            _b, slur_boxes, _h = _omr_boxes(omr_path, getattr(score, "_omr_sheet", 1))
            rt = _sheet_root(omr_path, getattr(score, "_omr_sheet", 1))
            for el in rt.iter():
                if el.tag in ("clef", "alter", "key-alter", "time-number", "time-whole", "barline",
                              "staff-barline", "brace", "bracket", "repeat-dot", "fermata", "dynamics"):
                    bb = el.find("bounds")
                    # 확실히 인식된 기호만(0.5 이상) — "교회" 13마디 꾸밈음은 Audiveris가 f(0.231)로 오인해 덮었다
                    if bb is not None and float(el.get("grade") or 0) >= 0.5:
                        sym_boxes.append(tuple(float(bb.get(k)) for k in ("x", "y", "w", "h")))
        except Exception:
            slur_boxes, sym_boxes = [], []
    model_boxes = {}
    for m in score.measures:
        for e in m.elements:
            if e.src_bbox:
                model_boxes.setdefault(m.system, []).append(e.src_bbox)
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    out, seen = [], set()
    for m in score.measures:
        grp = staff_groups.get(m.system) or []
        graces_ = [e for e in m.elements if e.is_grace and e.src_bbox]
        for main in sorted(m.elements, key=lambda e: e.src_x):
            if main.kind != "note" or main.is_grace or not main.src_bbox or main.staff_no - 1 >= len(grp):
                continue
            ys = grp[main.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            mx, my, mw, mh = main.src_bbox
            # 이미 꾸밈음이 있는 음은 건드리지 않는다([v10.02] 전에는 꾸밈음이 하나라도 있는 마디를 통째로 건너뛰었다 — 자진농부가 1마디)
            if any(q.staff_no == main.staff_no and mx - 3.6 * il < q.src_bbox[0] < mx + 0.5 * mw for q in graces_):
                continue
            x0, x1 = int(max(0, mx - 3.4 * il)), int(max(0, mx - 0.3 * il))
            y0, y1 = int(max(0, my + mh / 2 - 3 * il)), int(min(H, my + mh / 2 + 3 * il))
            if x1 - x0 < il:
                continue
            reg = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
            k = max(3, int(il * 1.6))
            hl = cv2.morphologyEx(reg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
            vl = cv2.morphologyEx(reg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
            rest = reg & (1 - hl) & (1 - vl)
            rest = cv2.morphologyEx(rest, cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(il * 0.3)))))
            rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(il * 0.3)),) * 2))
            n, _lab, st, _c = _ccs(rest, 8)
            best = None
            for j in range(1, n):
                bx, by, bw, bh, area = st[j]
                # 작은 머리: 폭 0.55~1.1칸, 높이 0.4~0.85칸, 꽉 찬 타원
                if not (0.62 * il <= bw <= 1.1 * il and 0.5 * il <= bh <= 0.85 * il and area >= 0.5 * bw * bh):
                    _dbg.append((m.number, cur_reason := "size", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                    continue
                gx0, gy0 = x0 + bx, y0 + by
                gx1, gy1 = gx0 + bw, gy0 + bh
                cxg, cyg = (gx0 + gx1) / 2.0, (gy0 + gy1) / 2.0
                if any(kx - 0.2 * il <= cxg <= kx + kw + 0.2 * il and ky - 0.2 * il <= cyg <= ky + kh + 0.2 * il
                       for kx, ky, kw, kh in model_boxes.get(m.system, [])):
                    continue                         # 인식된 음표·쉼표
                # 머리가 main과 같은 보표에 있어야 한다: 가장 가까운 보표가 main의 보표(옆 보표 머리 제외)
                def _dist(yy):
                    return 0 if yy[0] <= cyg <= yy[4] else min(abs(cyg - yy[0]), abs(cyg - yy[4]))
                if min(range(len(grp)), key=lambda q: _dist(grp[q])) != main.staff_no - 1 or _dist(ys) > 2.0 * il:
                    _dbg.append((m.number, cur_reason := "staff", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                    continue

                def colr(c, ya, yb, thr=140):
                    if not (0 <= c < W) or yb <= ya:
                        return 0.0
                    col = gray[max(0, int(ya)):min(H, int(yb)), max(0, c - 1):c + 2] < thr
                    return float(col.any(axis=1).mean()) if col.size else 0.0
                # 인식된 음자리표·임시표·마디선·박자표 등 기호 안이면 그 기호의 일부다
                if any(kx - 2 <= cxg <= kx + kw + 2 and ky - 2 <= cyg <= ky + kh + 2
                       for kx, ky, kw, kh in sym_boxes):
                    _dbg.append((m.number, cur_reason := "symbol", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                    continue
                # ⓪ 머리는 홀로 떨어져 있다: 머리를 0.35칸 넓힌 테두리에 잉크가 거의 없어야 한다(오선 줄 자리와
                #    오른쪽 기둥 자리는 뺀다). 음자리표 꼬리·빔 끝·화음 머리·임시표·마디선·꼬리 끝은 다른 기호에
                #    붙어 있어 여기서 걸러진다.
                pad_ = max(2, int(0.35 * il))
                ra0, ra1 = max(0, int(gy0) - pad_), min(H, int(gy1) + pad_)
                rb0, rb1 = max(0, int(gx0) - pad_), min(W, int(gx1) + pad_)
                ring = (gray[ra0:ra1, rb0:rb1] < 140).copy()
                ring[int(gy0) - ra0:int(gy1) - ra0, int(gx0) - rb0:int(gx1) - rb0] = False
                for ly in ys:                                       # 오선 줄
                    r0_, r1_ = int(ly - 0.12 * il) - ra0 - 1, int(ly + 0.12 * il) - ra0 + 2
                    ring[max(0, r0_):max(0, r1_), :] = False
                sc0 = int(gx1) - 4 - rb0                            # 오른쪽 위 기둥 자리
                ring[:max(0, int(gy0) + 2 - ra0), max(0, sc0):sc0 + 9] = False
                if ring.size and ring.mean() > 0.12:
                    _dbg.append((m.number, cur_reason := "ring", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                    continue
                # ① 오른쪽 끝에서 위로 올라가는 짧은 기둥(1.1칸 이상 — 꾸밈음 기둥은 보통 기둥보다 짧다)
                L = 1.1 * il
                cols = range(int(gx1) - 4, int(gx1) + 5)
                # 스캔에서 가는 기둥은 끊기거나 흐리다 — 회색(밝기 200 미만)까지 센다("교회" 36마디 꾸밈음은
                # 1px 회색 기둥이라 진한 잉크만 세면 놓쳤다. 모양 검사가 여럿이라 오탐은 늘지 않음)
                if max(colr(c, gy0 - L, gy0 + 2, 200) for c in cols) < 0.5:
                    _dbg.append((m.number, cur_reason := "stem", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                    continue
                # ①-2 기둥이 2.8칸보다 길면 보통 음의 기둥(꼬리 끝)이나 마디선이다(꾸밈음 기둥은 짧다)
                bc = max(cols, key=lambda c: colr(c, gy0 - L, gy0 + 2))
                run, gap_, yy = 0, 0, int(gy0)
                while yy > 0 and gap_ <= 2:
                    yy -= 1
                    if (gray[yy, max(0, bc - 1):bc + 2] < 140).any():
                        run += 1 + gap_
                        gap_ = 0
                    else:
                        gap_ += 1
                if run > 2.8 * il:
                    _dbg.append((m.number, cur_reason := "stemlong", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                    continue
                # ①-3 머리 바로 위(기둥 자리 제외)는 비어 있어야 한다 — 꼬리 끝·음자리표 꼬리는 위·왼쪽에 몸통이 있다
                above = gray[max(0, int(gy0 - 1.2 * il)):max(0, int(gy0 - 0.15 * il)),
                             int(gx0):max(int(gx0) + 1, int(gx1) - 4)] < 140
                if above.size:
                    # 오선·덧줄(가로로 꽉 찬 줄)은 빼고 본다 — 덧줄 위 꾸밈음("교회" 51마디 왼손)
                    rows_ = above.mean(axis=1) < 0.7
                    above = above[rows_] if rows_.any() else above[:0]
                if above.size and above.mean() > 0.2:      # 사선(꾸밈음 빗금)은 ~0.12, 꼬리·음자리표 몸통은 0.4 이상
                    _dbg.append((m.number, cur_reason := "above", int(x0 + bx), int(y0 + by), round(float(above.mean()), 3))) if _dbg is not None else None
                    continue
                # ② 그 기둥이 머리 아래로도 이어지면 ♯의 세로획·마디선이다
                if max(colr(c, gy1 + 2, gy1 + 1.0 * il) for c in cols) > 0.6:
                    _dbg.append((m.number, cur_reason := "below", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                    continue
                # ③ 머리 왼쪽으로 잉크가 이어지면 빔 끝(기둥과 만나는 모서리)이다
                # (오선 줄 자리는 빼고 본다 — 줄 위에 걸친 꾸밈음은 오선이 왼쪽으로 이어진다)
                rows = [r for r in range(int(gy0), int(gy1))
                        if all(abs(r - ly) > max(2.0, 0.12 * il) for ly in ys)]
                if rows:
                    left = gray[rows, max(0, int(gx0 - 0.5 * il)):max(0, int(gx0) - 1)] < 140
                    if left.size and left.mean() > 0.35:   # 빔은 빽빽(0.6↑), 꾸밈음 빗금은 가는 사선
                        _dbg.append((m.number, cur_reason := "left", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                        continue
                # ④ 기둥 꼭대기에서 오른쪽으로 길게(1.2칸 넘게) 이어지는 굵은 가로 잉크는 빔 — 꾸밈음의
                #    꼬리는 짧다(실제 음의 기둥에 빔이 붙은 경우 제외)
                topy = int(gy0 - 2.6 * il)
                beam = gray[max(0, topy):int(gy0 - 0.8 * il), int(gx1) + 2:min(W, int(gx1 + 1.1 * il))] < 140
                def _maxrun(col):
                    best_, cur_ = 0, 0
                    for v_ in col:
                        cur_ = cur_ + 1 if v_ else 0
                        best_ = max(best_, cur_)
                    return best_
                # 빔 = 한 덩어리로 두꺼운 띠(0.35칸 이상). 이음줄·꼬리처럼 가는 선이 겹친 것은 빔이 아니다
                if beam.size and np.mean([_maxrun(beam[:, c]) >= 0.35 * il for c in range(beam.shape[1])]) > 0.6:
                    _dbg.append((m.number, cur_reason := "beamtop", int(x0 + bx), int(y0 + by))) if _dbg is not None else None
                    continue
                # [v6.74] 다른 음표의 기둥 끝 꼬리(8분음표 꼬리의 끝 뭉치)를 작은 머리로 본 것 — 같은 세로 자리에
                # 머리가 있고(기둥 길이 2~4.5칸 떨어짐) 그 사이를 기둥이 잇는다(천 개의 바람이 되어 35·36·47·55마디:
                # 아래 기둥 8분음표의 꼬리 → 가짜 앞꾸밈음 + 가로선 이음줄)
                _flag = False
                for e_ in m.elements:
                    if e_.kind != "note" or e_.is_grace or not e_.src_bbox or e_.staff_no != main.staff_no:
                        continue
                    hx, hy, hw, hh = e_.src_bbox
                    if not (hx - 0.6 * il <= (gx0 + gx1) / 2.0 <= hx + hw + 1.0 * il):
                        continue
                    hcy, gcy = hy + hh / 2.0, (gy0 + gy1) / 2.0
                    if not (2.0 * il <= abs(gcy - hcy) <= 4.5 * il):
                        continue
                    ya_, yb_ = int(min(hcy, gcy) + 0.6 * il), int(max(hcy, gcy) - 0.3 * il)
                    if yb_ - ya_ < 3:
                        continue
                    for c_ in range(int(hx - 2), int(hx + hw + 3)):
                        if 0 <= c_ < W and (gray[ya_:yb_, c_] < 140).mean() > 0.85:
                            _flag = True
                            break
                    if _flag:
                        break
                if _flag:
                    _dbg.append((m.number, cur_reason := "flagtip", int(gx0), int(gy0))) if _dbg is not None else None
                    continue
                d = mx - gx1
                if best is None or d < best[0]:
                    best = (d, (int(gx0), int(gy0), int(gx1), int(gy1)))
            if best is None:
                continue
            gx0, gy0, gx1, gy1 = best[1]
            # 본음: 같은 보표에서 이 머리 바로 오른쪽(가장 가까운) 음 — 지금 본 음보다 더 가까운 음이 있으면 그 음
            right = [e for e in m.elements if e.staff_no == main.staff_no and e.kind == "note" and e.src_bbox
                     and not e.is_grace and e.src_bbox[0] > gx1 - 0.2 * il]
            if right and min(right, key=lambda e: e.src_bbox[0]) is not main:
                continue
            key = (m.number, gx0 // 4, gy0 // 4)
            if key in seen:
                continue
            seen.add(key)
            # 음높이: 그 자리 음자리표
            cl = staff_clefs.get(m.system) or []
            clef = cl[main.staff_no - 1] if main.staff_no - 1 < len(cl) else ("F" if main.staff_no >= 2 else "G")
            for mm in score.measures:
                if mm.system != m.system or mm.number > m.number:
                    continue
                for e in sorted(mm.elements, key=lambda e: e.src_x):
                    if e.staff_no == main.staff_no and e.clef_change and (mm.number < m.number or e.src_x <= gx0):
                        clef = e.clef_change
            steps = int(round(((gy0 + gy1) / 2.0 - ys[0]) / (il / 2.0)))
            dia = _DIA_TOP.get(clef, 38) - steps
            step, octave = _STEP[dia % 7], dia // 7
            alter = _alter_map(score.key_at(m.number)).get(step, 0)
            el = Element(kind="note", duration_base=8, dotted=False, step=step, octave=octave, alter=alter,
                         src_bbox=(gx0, gy0, gx1 - gx0, gy1 - gy0), src_x=gx0, staff_no=main.staff_no,
                         voice_no=main.voice_no, is_grace=True, synthetic=True)
            el.suggested = True
            # 꾸밈음 → 본음 이음줄: 그 구간을 지나는 이음줄 곡선이 원본(인식된 곡선)에 있으면 함께 넣는다
            slur = any(sx <= gx1 + il and sx + sw >= mx - il and sy - 2 * il <= gy0 <= sy + sh + 3 * il
                       for sx, sy, sw, sh in slur_boxes)
            # [v2.30] 원본에 그 이음줄 곡선이 있으면 곡선 그대로 쓰도록 찾아 둔다
            slur_curve = None
            slur_below = False
            for (sx, sy, sw, sh), cv in zip(slur_boxes, _slur_curves(omr_path, getattr(score, "_omr_sheet", 1))
                                            if omr_path else []):
                if cv and sx <= gx1 + il and sx + sw >= mx - il and sy - 2 * il <= gy0 <= sy + sh + 3 * il:
                    slur_curve, slur = cv, True
                    break
            if not slur:
                # 원본 그림에서: 꾸밈음 기둥 오른쪽 ~ 본음 사이 위쪽을 가로지르는 곡선(대부분의 열에 잉크)
                top_ = min(gy0, my) - 2.8 * il
                bot_ = min(gy0, my) - 0.2 * il
                ca, cb = int(gx1 + 0.6 * il), int(mx + mw * 0.5)
                def _no_lines(msk):
                    # [v7.43] 오선(거의 모든 열에 잉크인 가로줄)은 빼고 본다 — 오선 한 줄만으로 '이음줄 있음'이 되어
                    # 오선 위에 납작한 가짜 이음줄이 그려졌다(쾌지나칭칭나네 꾸밈음 → 본음, 얼룩처럼 보임)
                    if msk.size:
                        msk = msk.copy()
                        msk[msk.mean(axis=1) > 0.8, :] = False
                    return msk

                def _curved(cv_):
                    if not cv_:
                        return False
                    ya_, yb_ = cv_[1], cv_[7]
                    return abs((cv_[3] + cv_[5]) / 2.0 - (ya_ + yb_) / 2.0) >= 0.12 * il
                if cb - ca >= 3:
                    arc = _no_lines(gray[max(0, int(top_)):max(0, int(bot_)), ca:cb] < 140)
                    slur = bool(arc.size) and arc.any(axis=0).mean() > 0.7
                    if slur and slur_curve is None and not _curved(_trace_curve(arc, ca, max(0, int(top_)))):
                        slur = False
                    if slur and slur_curve is None:
                        slur_curve = _trace_curve(arc, ca, max(0, int(top_)))      # [v2.30] 원본 잉크로 곡선
                    if not slur:
                        # 아래로 휜 이음줄(머리 아래 — "교회" 36마디)
                        lo_ = max(gy1, my + mh) + 0.2 * il
                        arc2 = _no_lines(gray[int(lo_):min(H, int(lo_ + 2.6 * il)), ca:cb] < 140)
                        slur = bool(arc2.size) and arc2.any(axis=0).mean() > 0.7
                        if slur and slur_curve is None and not _curved(_trace_curve(arc2, ca, int(lo_))):
                            slur = False
                    if not slur:
                        # [v7.43] 꾸밈음 머리 아래에서 본음 기둥으로 올라가는 짧은 이음줄(본음 기둥이 아래로 — 쾌지나칭칭나네)
                        la_, lb_ = int(gx0 + 0.3 * (gx1 - gx0)), int(mx)
                        lt_, lbt = int(gy1 - 0.1 * il), int(min(H, gy1 + 1.4 * il))
                        if lb_ - la_ >= 3 and lbt - lt_ >= 3:
                            arc3 = _no_lines(gray[lt_:lbt, la_:lb_] < 140)
                            cv3 = _trace_curve(arc3, la_, lt_) if arc3.size else None
                            if arc3.size and arc3.any(axis=0).mean() > 0.7 and _curved(cv3) \
                                    and (cv3[3] + cv3[5]) / 2.0 > (cv3[1] + cv3[7]) / 2.0:
                                slur, slur_below = True, True
                                if slur_curve is None:
                                    slur_curve = cv3
                        slur_below = slur
                        if slur and slur_curve is None:
                            slur_curve = _trace_curve(arc2, ca, int(lo_))
            acc = {1: "♯", -1: "♭"}.get(alter, "")
            out.append({"measure": m.number, "element": el, "chord_with": None, "kind": "grace",
                        "main": main, "slur": slur, "slur_curve": slur_curve, "slur_below": slur_below,
                        "blob": {"box": (gx0, gy0, gx1, gy1), "il": il, "kind": "grace", "line": m.system,
                                 "staff_no": main.staff_no, "measure": m.number},
                        "text": f"{m.number}마디 · 꾸밈음 {step}{acc}{octave} → "
                                f"{main.step}{ {1: '♯', -1: '♭'}.get(main.alter, '') }{main.octave} 앞"})
    return out


def drop_phantom_heads(score, omr_path, img_bgr, scale=1.0):
    """[v2.01 유령 머리] Audiveris가 빔·이음줄이 겹친 자리 등을 음표 머리로 잘못 읽은 것("교회" 19마디 왼손:
    빔+붙임줄 자리의 'B3' — 신뢰도 0.295, 페이지에서 가장 낮음)을 지운다. 신뢰도만으로는 못 가른다
    (4쪽의 촘촘한 화음은 0.16~0.40인데 진짜). 그래서 원본 잉크를 함께 본다:
      · 검정 머리: 신뢰도 < 0.4 이고 머리 안쪽 타원의 잉크가 80% 미만(진짜 머리는 0.84~1.0, 유령은 0.65~0.69)
      · 빈 머리: 신뢰도 < 0.4 이고 안쪽이 비고(15% 미만) 테두리 잉크도 약함(60% 미만)
    화음 구성음이면 바로 지우고, 혼자 있는 음이면 지워도 마디 검사가 나빠지지 않을 때만 지운다.
    반환: 지운 개수."""
    from score import editing as ed
    if not omr_path or img_bgr is None:
        return 0
    gray = _gray(img_bgr, scale)
    root = _sheet_root(omr_path, getattr(score, "_omr_sheet", 1))
    bad = []
    _hs = [float(h.find("bounds").get("h")) for h in root.iter("head")
           if h.find("bounds") is not None and float(h.get("grade") or 1.0) >= 0.6]
    _med_h = float(np.median(_hs)) if _hs else 0.0
    for h in root.iter("head"):
        g = float(h.get("grade") or 1.0)
        b = h.find("bounds")
        if g >= 0.4 or b is None:
            continue
        if g < 0.3 and _med_h and float(b.get("h")) < 0.8 * _med_h and "VOID" not in (h.get("shape") or ""):
            # [v7.32] 빔 끝을 납작한 머리로 읽음(성가 284번 14·18마디: 코드 이름 'A'와 겹친 빔 오른쪽 끝을 G5 머리
            # 0.23, 높이 21 — 진짜 머리 29)으로 — 빔은 꽉 찬 잉크라 안쪽 잉크로는 못 가른다. 납작하고 신뢰도 낮은 것
            bad.append((float(b.get("x")), float(b.get("y"))))
            continue
        x, y, w, hh = (float(b.get(k)) for k in ("x", "y", "w", "h"))
        sub = (gray[int(y):int(y + hh), int(x):int(x + w)] < 140).astype(np.uint8)
        if sub.size == 0:
            continue
        H_, W_ = sub.shape
        yy, xx = np.mgrid[0:H_, 0:W_]
        r = ((xx - W_ / 2) / (W_ / 2)) ** 2 + ((yy - H_ / 2) / (H_ / 2)) ** 2
        inner, ring = float(sub[r < 0.35].mean()), float(sub[(r >= 0.45) & (r < 1.0)].mean())
        void = "VOID" in (h.get("shape") or "")
        if (void and inner < 0.15 and ring < 0.6) or (not void and inner < 0.8):
            bad.append((x, y))
    score._phantom_heads = list(bad)        # 'Audiveris가 찾고 뺀 머리'로 다시 제안되지 않게
    removed = 0
    good = ("ok", "anacrusis", "time_change")
    for bx, by in bad:
        for m in score.measures:
            hit = [e for e in m.elements if e.src_bbox and abs(e.src_bbox[0] - bx) <= 4 and abs(e.src_bbox[1] - by) <= 4]
            if not hit:
                continue
            e = hit[0]
            mates = [o for o in m.elements if o is not e and e.chord_group != -1 and o.chord_group == e.chord_group]
            if not mates:
                before = ed.validate(score).get(m.number, ("",))[0]
                m.elements.remove(e)
                after = ed.validate(score).get(m.number, ("",))[0]
                if before in good and after not in good:
                    m.elements.append(e)               # 나빠지면 되돌린다
                    break
            else:
                m.elements.remove(e)
                if len(mates) == 1:
                    mates[0].chord_group = -1
            score.arcs = [a for a in score.arcs if a.start is not e and a.stop is not e]
            removed += 1
            break
    return removed


def _fit_curve(mask, x_off, y_off, il):
    """열마다 잉크 가운데 y에 2차식을 맞추고(어긋난 조각은 버리고 다시 맞춤) 3차 곡선으로."""
    cols = [(c, float(np.nonzero(mask[:, c])[0].mean())) for c in range(mask.shape[1]) if mask[:, c].any()]
    if len(cols) < 6:
        return None
    xs = np.array([c for c, _ in cols], float)
    ys = np.array([y for _, y in cols], float)
    keep = np.ones(len(xs), bool)
    for _ in range(3):
        if keep.sum() < 6:
            return None
        co = np.polyfit(xs[keep], ys[keep], 2)
        res = np.abs(np.polyval(co, xs) - ys)
        keep = res <= max(0.5 * il, 3.0)
    co = np.polyfit(xs[keep], ys[keep], 2)
    x0, x1 = xs[keep].min(), xs[keep].max()
    f = lambda x: float(np.polyval(co, x))
    d0 = float(np.polyval(np.polyder(co), x0))
    qx, qy = (x0 + x1) / 2.0, f(x0) + d0 * (x1 - x0) / 2.0          # 2차 베지어 제어점(두 접선의 만남)
    p0, p2 = (x0, f(x0)), (x1, f(x1))
    c1 = (p0[0] + 2.0 / 3 * (qx - p0[0]), p0[1] + 2.0 / 3 * (qy - p0[1]))
    c2 = (p2[0] + 2.0 / 3 * (qx - p2[0]), p2[1] + 2.0 / 3 * (qy - p2[1]))
    return (p0[0] + x_off, p0[1] + y_off, c1[0] + x_off, c1[1] + y_off, c2[0] + x_off, c2[1] + y_off,
            p2[0] + x_off, p2[1] + y_off)


def _fit_poly(mask, x_off, y_off, il):
    """[v2.31] 원본 잉크를 따라가는 꺾은선(점 목록): 열마다 잉크 가운데 y에 4차식을 맞추고 어긋난 조각을 버린
    뒤, 남은 열 범위에서 4px마다 점을 찍는다(납작한 꼭대기·가파른 끝을 한 곡선보다 잘 따라간다)."""
    cols = [(c, float(np.nonzero(mask[:, c])[0].mean())) for c in range(mask.shape[1]) if mask[:, c].any()]
    if len(cols) < 8:
        return None
    xs = np.array([c for c, _ in cols], float)
    ys = np.array([y for _, y in cols], float)
    keep = np.ones(len(xs), bool)
    deg = 4 if len(xs) >= 20 else 2
    for _ in range(3):
        if keep.sum() < deg + 3:
            return None
        co = np.polyfit(xs[keep], ys[keep], deg)
        keep = np.abs(np.polyval(co, xs) - ys) <= max(0.45 * il, 3.0)
    co = np.polyfit(xs[keep], ys[keep], deg)
    x0, x1 = xs[keep].min(), xs[keep].max()
    pts = [(float(x) + x_off, float(np.polyval(co, x)) + y_off) for x in np.arange(x0, x1 + 1, 4.0)]
    return pts if len(pts) >= 3 else None


def trace_arc_between(img_bgr, a, b, staff_ys, dy=0.0, prefer_above=None, heads=None, limits=None):
    """[v2.31] 사용자가 넣은 이음줄의 원본 곡선 찾기: 두 음(a→b) 사이, 위·아래 띠에서 오선·기둥(곧은 선)을 지우고
    남는 '가로로 긴 얇은 덩어리'를 곡선으로 보고 따낸다. 둘 다 있으면 넓게 걸친 쪽(같으면 prefer_above 쪽).
    좌표: 그 페이지 그림 기준으로 찾고 곡 좌표(dy 더함)로 돌려준다. 못 찾으면 None."""
    gray = _gray(img_bgr, 1.0)
    H, W = gray.shape[:2]
    il = (staff_ys[4] - staff_ys[0]) / 4.0
    ax0, ay0, aw, ah = a.src_bbox
    bx0, by0, bw, bh = b.src_bbox
    ay, by = ay0 - dy + ah / 2.0, by0 - dy + bh / 2.0
    xa, xb = int(ax0), int(bx0 + bw)
    if xb - xa < il:
        return None
    lo_y, hi_y = min(ay, by, staff_ys[0]), max(ay, by, staff_ys[4])
    bands = {"above": (int(max(0, min(ay, by) - 6 * il)), int(min(ay, by) + 0.3 * il)),
             "below": (int(max(ay, by) - 0.3 * il), int(min(H, max(ay, by) + 6 * il)))}
    # [v2.52] 이웃 보표 영역은 찾지 않는다(오른손 아래 띠가 왼손 오선 위 이음줄까지 닿아 엉뚱한 곡선을 잡았다
    # — "교회" 9마디). limits = (위 한계, 아래 한계): 이웃 보표와의 가운데(페이지 좌표)
    if limits:
        lo_lim, hi_lim = limits
        bands = {k: (max(v[0], int(lo_lim - dy)) if lo_lim is not None else v[0],
                     min(v[1], int(hi_lim - dy)) if hi_lim is not None else v[1]) for k, v in bands.items()}
    # 곡선이 있어야 할 높이: 기둥 쪽이면 기둥 끝(머리에서 약 3.5칸), 머리 쪽이면 머리 바로 옆(약 1칸)
    def _expect_y(side):
        stem_side = (prefer_above is not None) and (side == ("above" if prefer_above else "below"))
        off = 3.5 * il if stem_side else 1.0 * il
        return (min(ay, by) - off) if side == "above" else (max(ay, by) + off)
    found = {}
    for side, (y0, y1) in bands.items():
        if y1 - y0 < il:
            continue
        reg = (gray[y0:y1, xa:xb] < 140).astype(np.uint8)
        # 오선은 '알고 있는 줄 자리'만 지운다 — 모양(가로로 긴 선)으로 지우면 납작한 이음줄 꼭대기까지
        # 지워졌다("교회" 7마디 오른손 위 이음줄)
        hl = np.zeros_like(reg)
        for ly in staff_ys:
            r0, r1 = int(ly - 0.12 * il) - y0, int(ly + 0.12 * il) + 1 - y0
            if r1 > 0 and r0 < reg.shape[0]:
                hl[max(0, r0):min(reg.shape[0], r1), :] = 1
        # 음표 머리(같은 보표의 모든 머리)는 지운다 — 머리 조각이 곡선 끝을 머리로 끌어내리지 않게
        for hx, hy, hw, hh in (heads or []):
            hy -= dy
            pad = 0.3 * il
            c0, c1_ = int(hx - pad) - xa, int(hx + hw + pad) - xa
            r0, r1 = int(hy - pad) - y0, int(hy + hh + pad) - y0
            if c1_ > 0 and r1 > 0 and c0 < reg.shape[1] and r0 < reg.shape[0]:
                reg[max(0, r0):min(reg.shape[0], r1), max(0, c0):min(reg.shape[1], c1_)] = 0
        rest = reg & (1 - hl)
        # 오선 줄을 지운 틈(줄 굵기만큼)을 세로로 다시 잇는다 — 오선을 따라 지나가는 이음줄이 끊기지 않게
        rest = cv2.morphologyEx(rest, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(5, int(il * 0.45)))))
        vl = cv2.morphologyEx(rest, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(il)))))
        rest = rest & (1 - vl)                   # 기둥(세로로 긴 선)
        rest = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        n, lab, st, _c = _ccs(rest, 8)
        # 오선을 따라 지나가는 곡선은 오선을 지우면 여러 조각으로 끊긴다 — 얇은 곡선 조각을 모두 모아 함께 본다
        keep = np.zeros(n, dtype=bool)
        for j in range(1, n):
            x, y, w, h, area = st[j]
            if area < 6 or h > 3.2 * il:
                continue                         # (가파른 곡선 끝 조각은 좁다 — 폭으로 거르지 않고, 어긋난 조각은 맞춤에서 버린다)
            if area > 0.5 * w * h and h > 0.6 * il:
                continue                         # 머리처럼 꽉 찬 덩어리
            keep[j] = True
        if keep.any():
            # 조각을 '사슬'로 묶는다(가까운 조각끼리 — 오선에 끊긴 곡선은 다시 이어지고, 떨어진 다른 곡선은 따로)
            kmask = keep[lab].astype(np.uint8)
            link = cv2.dilate(kmask, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.9 * il)),
                                                                                 max(3, int(0.5 * il)))))
            nc, clab, cst, _cc = _ccs(link, 8)
            span = float(xb - xa)
            best = None
            ey = _expect_y(side) - y0
            for c in range(1, nc):
                cm = (clab == c) & (kmask > 0)
                cols = np.nonzero(cm.any(axis=0))[0]
                if not len(cols):
                    continue
                cover = cm.any(axis=0).mean()
                extent = (cols.max() - cols.min()) / span
                if extent < 0.45 or cover < 0.3:
                    continue
                rows = np.nonzero(cm.any(axis=1))[0]
                dist = abs(rows.mean() - ey) / il
                key = (round(extent, 1), -dist)           # 두 음 사이를 넓게 덮는 것 먼저, 같으면 있어야 할 높이에 가까운 것
                if best is None or key > best[0]:
                    best = (key, cm, int(cols.max() - cols.min()))
            if best is not None:
                cv_ = _fit_poly(best[1], xa, y0, il)
                if cv_ is not None:
                    found[side] = (best[2], cv_)
    if not found:
        return None
    # 조판 규칙이 말하는 쪽(prefer_above)에서 찾았으면 그쪽 — 다른 성부의 이음줄을 잘못 잡지 않게
    if prefer_above is not None and ("above" if prefer_above else "below") in found:
        side = "above" if prefer_above else "below"
        return [(x, y + dy) for x, y in found[side][1]]
    if len(found) == 2:
        wa, wb = found["above"][0], found["below"][0]
        if abs(wa - wb) < 0.15 * (xb - xa) and prefer_above is not None:
            side = "above" if prefer_above else "below"
        else:
            side = "above" if wa >= wb else "below"
    else:
        side = next(iter(found))
    return [(x, y + dy) for x, y in found[side][1]]


def mark_unexplained_stems(score, gray, staff_groups):
    """[v2.32 검토 후 미사용 — 이웃 보표 기둥·가사 글자 획·묶음괄호 등도 '설명 안 되는 기둥'으로 잡혀
    교회 56마디 중 51마디에서 나와 쓰지 않는다. 기둥↔머리 relation이 없는 인식 기둥까지 걸러야 쓸 수 있음]
    [v2.32 설명 안 되는 기둥 — 실사용] 원본에 기둥(세로로 긴 선)이 있는데 인식된 어느 음의 기둥(src_stem)
    으로도 설명되지 않으면, 그 자리에 인식 못 한 음이 있다는 증거다. 마디마다
    measure.unexplained_stems = {보표: [x, ...]} 로 적는다(박자 검사에서 '쉼표 생략'으로 봐주지 않게).
    "교회" 9마디 오른손: G♯4 2분음표(머리·위 기둥 모두 Audiveris 미인식)의 위 기둥이 F♯4(아래 기둥)
    머리 바로 위에 남아 있다 — 같은 x지만 F♯4 기둥은 아래로만 뻗으므로 설명되지 않는다.
    오선 높이만큼 위아래 줄에 딱 맞는 세로선(마디선)은 뺀다."""
    H, W = gray.shape[:2]
    for m in score.measures:
        grp = staff_groups.get(m.system) or []
        res = {}
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            es = [e for e in m.elements if e.staff_no == sn and e.src_bbox]
            if not es:
                continue
            x0 = int(max(0, min(e.src_bbox[0] for e in es) - 1.5 * il))
            x1 = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in es) + 1.0 * il))
            y0 = int(max(0, ys[0] - 3.5 * il))
            y1 = int(min(H, ys[4] + 3.5 * il))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            reg = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
            vl = cv2.morphologyEx(reg, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, int(2.5 * il)))))
            n, _lab, st, _c = _ccs(vl, 8)
            stems = [getattr(e, "src_stem", None) for e in m.elements if getattr(e, "src_stem", None)]
            found = []
            for j in range(1, n):
                x, y, w, h, area = st[j]
                if w > 0.5 * il:
                    continue
                top, bot, cx = y + y0, y + h + y0, x + x0 + w / 2.0
                if abs(top - ys[0]) < 0.3 * il and abs(bot - ys[4]) < 0.3 * il:
                    continue                                   # 마디선
                # 인식된 기둥으로 덮이지 않는 길이
                cover = 0.0
                for sx_, st_t, st_b in stems:
                    if abs(sx_ - cx) <= 6:
                        cover += max(0.0, min(bot, st_b) - max(top, st_t))
                if (bot - top) - cover >= 2.0 * il:
                    found.append(cx)
            if found:
                res[sn] = found
        m.unexplained_stems = res


def split_two_stem_seconds(score, gray, staff_groups):
    """[v7.00] 2도 화음으로 읽힌 두 음에 기둥이 따로 있으면 이어지는 두 음이다(노래로 배우는 음악사 72마디: 빔으로
    묶인 16분음표 A·B가 바짝 붙어 인쇄되어 Audiveris가 빔을 놓치고 4분음표 2도 화음으로 읽음). 박자가 맞지 않는
    마디에서만: 화음의 두 머리가 가로로 0.7칸 넘게 어긋나 있고, 위 기둥 화음이면 오른쪽 머리의 오른쪽 끝에(아래
    기둥이면 왼쪽 머리의 왼쪽 끝에) 2.5칸 넘는 세로 기둥 잉크가 따로 있을 때 둘로 뗀다. 길이는 기둥 끝의 빔 수로."""
    from score import editing as ed
    H, W = gray.shape[:2]
    good = ("ok", "anacrusis", "time_change")
    out = []
    st_all = ed.validate(score)
    for m in score.measures:
        if (st_all.get(m.number) or ("ok",))[0] in good:
            continue
        grp = (staff_groups or {}).get(m.system) or []
        chords = {}
        for e in m.elements:
            if e.kind == "note" and not e.is_grace and e.src_bbox and getattr(e, "chord_group", -1) not in (-1, None):
                chords.setdefault((e.staff_no, e.voice_no, e.chord_group), []).append(e)
        for (sn, _v, _cg), mem in chords.items():
            if len(mem) != 2 or sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            a, b = sorted(mem, key=lambda e: e.src_bbox[0])
            if not (0.7 * il <= b.src_bbox[0] - a.src_bbox[0] <= 1.6 * il):
                continue
            if abs((a.src_bbox[1] - b.src_bbox[1])) > 0.8 * il or a.duration_base < 4 or a.dotted:
                continue
            st_ = getattr(a, "src_stem", None) or getattr(b, "src_stem", None)
            if not st_:
                continue
            cy = a.src_bbox[1] + a.src_bbox[3] / 2.0
            up = (cy - st_[1]) > (st_[2] - cy)
            tgt = b if up else a                       # 기둥이 따로 있어야 하는 머리
            ty = tgt.src_bbox[1] + tgt.src_bbox[3] / 2.0
            xe = tgt.src_bbox[0] + tgt.src_bbox[2] if up else tgt.src_bbox[0]
            best = None
            for c in (range(int(xe) - 4, int(xe) + 9) if up else range(int(xe) - 8, int(xe) + 5)):
                if not (1 <= c < W - 1) or abs(c - st_[0]) < 0.5 * il:
                    continue
                y, n = int(ty), 0
                dy_ = -1 if up else 1
                while 0 <= y < H and (gray[y, c - 1:c + 2] < 140).any():
                    y += dy_
                    n += 1
                if best is None or n > best[1]:
                    best = (c, n, y)
            if best is None or best[1] < 2.5 * il:
                continue
            c, _n, tip = best
            other = a if up else b
            if not getattr(other, "src_stem", None):
                other.src_stem = st_
            tgt.src_stem = (float(c), float(min(tip, ty)), float(max(tip, ty)))
            nb = max(_beam_at_stem(gray, tgt, il) or 0, _beam_at_stem(gray, other, il) or 0)
            if nb not in (1, 2):
                continue
            base = 8 if nb == 1 else 16
            a.chord_group = b.chord_group = -1
            a.duration_base = b.duration_base = base
            bg = max([e.beam_group for e in m.elements if e.beam_group is not None and e.beam_group >= 0] + [0]) + 1
            a.beam_group = b.beam_group = bg
            if b.src_x is not None and a.src_x is not None and b.src_x <= a.src_x:
                b.src_x = a.src_x + (b.src_bbox[0] - a.src_bbox[0])
            ia, ib = m.elements.index(a), m.elements.index(b)
            if ib < ia:
                m.elements[ia], m.elements[ib] = m.elements[ib], m.elements[ia]
            out.append(m.number)
    return [f"2도 화음으로 읽힌 두 음에 기둥이 따로 있어 빔으로 묶인 두 음으로 나눴습니다: "
            f"{', '.join(str(n) for n in out)}마디"] if out else []


def split_far_unisons(score, blobs):
    """[v2.54 화음 속 먼 같은 음 — 실사용] Audiveris가 빔·기둥을 못 읽은 음을 앞 화음에 붙이면, 화음 안에 같은
    음높이가 두 번(머리 폭 1.5배 넘게 떨어져) 들어간다("교회" 20·39마디 오른손 마지막 박: F♯4+B3 8분 화음과
    B3 8분이 빔으로 묶였는데 빔·뒤 기둥 미인식 → B3 셋째 음이 4분 화음에 붙음). 먼 쪽을 따로 떼고,
    두 음의 기둥 끝 사이에 인식 안 된 빔 모양 잉크가 있으면 둘 다 8분으로 바꿔 빔으로 묶는다(박 합은 그대로:
    4분 = 8분 + 8분). 증거로 쓴 잉크는 미인식 목록에서 뺀다. 반환: 안내 문구 목록."""
    notes = []
    used = set()
    for m in score.measures:
        groups = {}
        for e in m.elements:
            if e.kind == "note" and e.chord_group != -1 and e.src_bbox and not e.is_grace:
                groups.setdefault((e.staff_no, e.chord_group), []).append(e)
        next_cg = max([e.chord_group for e in m.elements] + [0]) + 1
        next_bg = max([e.beam_group for e in m.elements if e.beam_group is not None] + [0]) + 1
        for (sn, cg), mem in groups.items():
            if len(mem) < 3:
                continue
            xs = sorted(e.src_bbox[0] for e in mem)
            col = xs[len(xs) // 2]
            w = max(e.src_bbox[2] for e in mem)
            far = [e for e in mem if abs(e.src_bbox[0] - col) > 1.5 * w]
            for b in far:
                twin = [e for e in mem if e is not b and e not in far and (e.step, e.octave, e.alter) == (b.step, b.octave, b.alter)]
                if not twin:
                    continue
                rest = [e for e in mem if e is not b]
                for e_ in rest + [b]:
                    e_._split_touched = True     # (저장 파일 고치기에서 원본 기하 표시를 다시 맞추려고)
                b.chord_group = -1
                b.src_x = b.src_bbox[0]          # 화음 자리로 맞춰졌던 위치 → 자기 머리 자리(원본이 정한다)
                # 빔 증거: 화음 기둥 끝 높이 근처, 화음과 이 음 사이를 가로지르는 인식 안 된 잉크
                stem = next((e.src_stem for e in rest if getattr(e, "src_stem", None)), None)
                beam_blob = None
                if stem is not None:
                    sx_, top, bot = stem
                    up = abs(top - min(e.src_bbox[1] for e in rest)) > abs(bot - max(e.src_bbox[1] + e.src_bbox[3] for e in rest))
                    tip = top if up else bot
                    for bl in blobs:
                        if bl.get("kind") != "other" or id(bl) in used:
                            continue
                        x0, y0, x1, y1 = bl["box"]
                        il_ = bl.get("il", 20.0)
                        if x0 <= b.src_bbox[0] + w and x1 >= sx_ - 0.5 * il_ and y0 - 1.5 * il_ <= tip <= y1 + 1.5 * il_:
                            beam_blob = bl
                            break
                if beam_blob is not None and b.duration_base == 4 and all(e.duration_base == 4 for e in rest):
                    for e in rest + [b]:
                        e.duration_base = 8
                        e.beam_group = next_bg
                    next_bg += 1
                    used.add(id(beam_blob))
                    notes.append(f"{m.number}마디 · 화음에 잘못 붙은 {b.step}{b.octave}를 떼어 앞 화음과 8분음표 빔으로 묶었습니다"
                                 "(원본의 빔을 Audiveris가 못 읽음)")
                else:
                    notes.append(f"{m.number}마디 · 화음에 잘못 붙은 {b.step}{b.octave}를 따로 떼었습니다 — 길이를 확인하세요")
                next_cg += 1
    if used:
        blobs[:] = [bl for bl in blobs if id(bl) not in used]
    return notes


def apply_orphan_flags(score, omr_path, sheet=1):
    """[v2.56 꼬리는 읽었는데 길이에 안 들어간 음 — 실사용] Audiveris가 꼬리(FLAG_n)를 인식했고 그 꼬리가 어떤 음의
    원본 기둥 끝에 붙어 있는데, MusicXML에서는 그 음이 4분음표(꼬리가 있을 수 없는 길이)로 나온 경우 — 꼬리 수대로
    길이를 바로잡는다(FLAG_1 → 8분, FLAG_2 → 16분 …). 화음이면 구성음 모두. ("교회" 41마디 오른손: FLAG_1 0.917이
    A3·C4 화음 기둥 끝에 있는데 4분으로 나와 마디가 4.5박) 반환: 안내 문구 목록."""
    import re as _re
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return []
    flags = []
    for el in root.iter("flag"):
        shp = el.get("shape") or ""
        mo = _re.match(r"(?:SMALL_)?FLAG_(\d)", shp)
        b = el.find("bounds")
        if not mo or b is None or el.get("grade") is None or float(el.get("grade")) < 0.6:
            continue
        flags.append((int(mo.group(1)), float(b.get("x")), float(b.get("y")), float(b.get("w")), float(b.get("h"))))
    if not flags:
        return []
    notes = []
    for m in score.measures:
        done_cg = set()
        for e in m.elements:
            st = getattr(e, "src_stem", None)
            if e.kind != "note" or st is None or e.duration_base != 4 or e.is_grace:
                continue
            key = (e.staff_no, e.chord_group) if e.chord_group != -1 else ("e", id(e))
            if key in done_cg:
                continue
            sx_, top, bot = st
            for n, fx, fy, fw, fh in flags:
                # 꼬리는 기둥 끝(위 기둥이면 위 끝, 아래 기둥이면 아래 끝)에서 기둥 오른쪽으로 붙는다
                near_x = sx_ - 6 <= fx <= sx_ + 10
                near_y = abs(fy - top) <= 12 or abs((fy + fh) - bot) <= 12
                if near_x and near_y:
                    new = 4 * (2 ** n)
                    mem = [e] if e.chord_group == -1 else [x for x in m.elements
                                                          if x.chord_group == e.chord_group and x.staff_no == e.staff_no]
                    for x in mem:
                        x.duration_base = new
                    done_cg.add(key)
                    notes.append(f"{m.number}마디 · {'화음' if len(mem) > 1 else '음'} {e.step}{e.octave} — Audiveris가 읽은 "
                                 f"꼬리({n}개)를 길이에 반영했습니다(4분 → {new}분)")
                    break
    return notes


def find_hidden_voice_stems(score, gray, staff_groups, barlines=None):
    """[v2.70 보류 과제 P-1(C안) — 숨은 다른 성부 음] 인식된 음 머리의 '자기 기둥 반대쪽'으로, 머리 가장자리에서
    오선 2.5칸 넘게 뻗는 세로선이 있는데 인식된 어느 기둥으로도 설명되지 않으면 → 같은 자리에 기둥 방향이 반대인
    다른 성부 음이 있다(머리를 Audiveris가 못 읽음). ("교회" 9마디 오른손: F♯4(아래 기둥) 머리 위로 G♯4의 위 기둥)
    마디선 자리는 뺀다. 반환: 표시용 덩어리 목록(kind "hidden")."""
    H, W = gray.shape[:2]
    out = []
    bars = barlines or {}
    for m in score.measures:
        grp = staff_groups.get(m.system) or []
        stems = [e.src_stem for e in m.elements if getattr(e, "src_stem", None)]
        bl = list(bars.get(m.system) or [])
        for e in m.elements:
            st = getattr(e, "src_stem", None)
            dimg = getattr(e, "stem_dir_img", None)
            if e.kind != "note" or (st is None and dimg not in ("up", "down")) or not e.src_bbox or e.is_grace \
                    or e.staff_no - 1 >= len(grp) or e.duration_base == 1:
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            bx, by, bw, bh = e.src_bbox
            # 자기 기둥 방향: 원본 기둥이 있으면 그것, 없으면(되살린 머리 등) 그림에서 읽은 방향
            up = (st[1] < by - 0.5 * il) if st is not None else (dimg == "up")
            for ex in (int(bx + 1), int(bx + bw - 2)):
                if any(abs(ex - b) <= 8 for b in bl):
                    continue
                c0, c1 = max(0, ex - 2), min(W, ex + 3)
                run, gap = 0, 0
                yy = int(by + bh + 1) if up else int(by - 1)
                step = 1 if up else -1
                while 0 <= yy < H and gap <= 2:
                    if (gray[yy, c0:c1] < 150).any():
                        run += 1 + gap
                        gap = 0
                    else:
                        gap += 1
                    yy += step
                if run < 2.5 * il:
                    continue
                r_lo, r_hi = ((by + bh), (by + bh + run)) if up else ((by - run), by)
                covered = any(abs(s[0] - ex) <= 6 and (min(s[2], r_hi) - max(s[1], r_lo)) >= 0.5 * run for s in stems)
                if covered:
                    continue
                # 바로 옆에 그 방향 기둥을 가진 음이 이미 있으면(원본 기둥 정보만 없는 음) 그 음의 기둥이다
                want = "down" if up else "up"
                if any(o is not e and o.kind == "note" and o.staff_no == e.staff_no and o.src_bbox
                       and abs((o.src_bbox[0] + o.src_bbox[2] / 2.0) - ex) <= 1.5 * o.src_bbox[2]
                       and abs((o.src_bbox[1] + o.src_bbox[3] / 2.0) - (by + bh / 2.0)) <= 1.5 * il
                       and (getattr(o, "stem_dir_img", None) == want
                            or (getattr(o, "src_stem", None) and ((o.src_stem[1] < o.src_bbox[1]) == (want == "up"))))
                       for o in m.elements):
                    continue
                if any(o["measure"] == m.number and o["staff_no"] == e.staff_no and abs(o["x"] - ex) < 0.8 * il
                       for o in out):
                    continue
                out.append({"kind": "hidden", "line": m.system, "staff_no": e.staff_no, "il": il, "measure": m.number,
                            "x": ex, "dir": "down" if up else "up",
                            "box": (int(ex - 1.2 * il), int(by + bh / 2 - 0.8 * il), int(ex + 1.2 * il),
                                    int(by + bh / 2 + 0.8 * il))})
    return out




def _dot_count_up(gray, e, il):
    """[v6.15] 머리 오른쪽 셈점 수 — 위 칸까지(머리 가운데 −1.0칸 ~ +0.45칸). 줄 위 머리의 점은 위 칸에 찍힌다
    (예전 창 −0.75칸은 점 윗부분을 잘라 '창 가장자리 조각'으로 버렸다 — 성가 466·023·336번)."""
    H, W = gray.shape[:2]
    x0, y0, w, h = e.src_bbox
    cy = y0 + h / 2.0
    xa, xb = int(x0 + w + 0.1 * il), int(min(W, x0 + w + 1.6 * il))
    ya, yb = int(max(0, cy - 1.0 * il)), int(min(H, cy + 0.45 * il))
    if xb - xa < 3 or yb - ya < 3:
        return 0
    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    n, _l, st, _c = _ccs(reg, 8)
    return sum(1 for j in range(1, n)
               if 0.15 * il <= st[j][2] <= 0.6 * il and 0.15 * il <= st[j][3] <= 0.6 * il
               and abs(st[j][2] - st[j][3]) <= 0.3 * il
               and st[j][0] > 0 and st[j][1] > 0
               and st[j][0] + st[j][2] < reg.shape[1] and st[j][1] + st[j][3] < reg.shape[0])


def _add_visible_dots(m, gray, il_of):
    """[v6.15] 점이 보이는데 점 없는 음표(화음은 묶어서)에 점을 붙인다. 붙인 음표 목록(되돌리기용)."""
    groups = []
    for e in m.elements:
        if e.kind != "note" or e.is_grace or not e.src_bbox or e.dotted:
            continue
        il = il_of(m, e.staff_no)
        if not il or _dot_count_up(gray, e, il) != 1:
            continue
        cg = getattr(e, "chord_group", -1)
        grp = [x for x in m.elements if x is e or (cg not in (-1, None) and getattr(x, "chord_group", -2) == cg)]
        if not any(e in g for g in groups):
            groups.append(grp)
    changed = [x for g in groups for x in g]
    for x in changed:
        x.dotted = True
    return changed

def collapse_split_voices(score, staff_groups):
    """[v7.41] Audiveris가 한 성부를 여러 성부로 쪼갠 마디를 한 성부로 모아 본다(아 목동아 9·11마디: 같은 머리를
    기둥 위·아래 두 성부에 겹쳐 넣고, 8분 하나를 다른 성부로 보냄 / 라쿠카라차 중2 1마디: 8분 여섯을 세 성부로).
    · 같은 자리·같은 높이·같은 길이의 겹친 음은 하나만 남긴다(길이가 다르면 진짜 두 성부라 그만둔다)
    · 오선에서 멀리 떨어진 쉼표(가사 줄 등)는 뺀다
    · 같은 x의 음은 화음으로 묶는다(길이가 다르면 그만둔다)
    바로 맞으면 그대로 두고, 아니면 '잠정'으로 두어 뒤의 길이 고치기가 한 성부 마디로 손보게 한다.
    반환: 잠정 목록 [(마디, 원래 요소들, 원래 (요소, 성부, 화음))] — finish_collapse가 안 맞은 것을 되돌린다."""
    from score import editing as ed
    good = ("ok", "anacrusis", "time_change")
    v = ed.validate(score)
    pending = []
    cg_next = max([e.chord_group for m in score.measures for e in m.elements] + [0]) + 1
    for m in score.measures:
        st = v.get(m.number)
        if not st or st[0] in good or getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        for sn in sorted({e.staff_no for e in m.elements}):
            els = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if len({e.voice_no for e in els}) < 2 or sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            snap = (list(m.elements), [(e, e.voice_no, e.chord_group) for e in m.elements])

            def cx(e):
                return (e.src_bbox[0] + e.src_bbox[2] / 2.0) if e.src_bbox else float(e.src_x or 0)
            keep, drop, ok_ = [], [], True
            for e in sorted(els, key=cx):
                if e.kind == "rest" and e.src_bbox:
                    ry = e.src_bbox[1] + e.src_bbox[3] / 2.0
                    if ry < ys[0] - 2.5 * il or ry > ys[4] + 2.5 * il:
                        drop.append(e)
                        continue
                dup = next((q for q in keep if q.kind == e.kind == "note" and (q.step, q.octave) == (e.step, e.octave)
                            and abs(cx(q) - cx(e)) < 0.5 * il), None)
                if dup is not None:
                    if abs(dup.quarter_length() - e.quarter_length()) > 1e-6:
                        ok_ = False
                        break
                    drop.append(e)
                    continue
                keep.append(e)
            if not ok_:
                continue
            # 2) 진짜 두 성부인 마디: 겹친 음(같은 자리·높이·길이)마다 어느 성부 하나에만 남겨 보아 맞으면 그대로
            #    (아 목동아 11마디: 아래 성부 B3·C4는 진짜, 8분 G4만 아래 성부 둘에 겹쳐 들어가 위 성부가 0.5박 모자람)
            dgroups = []
            for e in sorted(els, key=cx):
                if e.kind != "note":
                    continue
                g_ = next((g for g in dgroups if (g[0].step, g[0].octave) == (e.step, e.octave)
                           and abs(cx(g[0]) - cx(e)) < 0.5 * il
                           and abs(g[0].quarter_length() - e.quarter_length()) < 1e-6), None)
                if g_ is not None:
                    g_.append(e)
                else:
                    dgroups.append([e])
            dgroups = [g for g in dgroups if len({x.voice_no for x in g}) > 1]
            if dgroups and len(dgroups) <= 4:
                import itertools as _it
                vset = sorted({e.voice_no for e in els})
                done2 = False
                base_els = list(m.elements)
                for choice in _it.product(*[[None] + vset for _g in dgroups]):
                    if all(c is None for c in choice):
                        continue
                    rm = []
                    for g, vc in zip(dgroups, choice):
                        if vc is None:                    # 두 성부가 함께 내는 같은 음(진짜 겹침)은 그대로
                            continue
                        keep1 = next((x for x in g if x.voice_no == vc), None)
                        if keep1 is None:
                            keep1 = g[0]
                        for x in g:
                            if x is not keep1:
                                rm.append(x)
                        keep1._v_save = keep1.voice_no
                        keep1.voice_no = vc
                    m.elements = [e for e in base_els if not any(e is r for r in rm)]
                    if ed.validate(score).get(m.number, ("",))[0] in good:
                        done2 = True
                        for g in dgroups:
                            for x in g:
                                if hasattr(x, "_v_save"):
                                    del x._v_save
                        break
                    for g in dgroups:
                        for x in g:
                            if hasattr(x, "_v_save"):
                                x.voice_no = x._v_save
                                del x._v_save
                    m.elements = base_els
                if done2:
                    score._collapsed_ok = list(getattr(score, "_collapsed_ok", []) or []) + [m.number]
                    continue
            groups_ = []
            for e in sorted(keep, key=cx):
                if groups_ and abs(cx(groups_[-1][0]) - cx(e)) < 0.5 * il and e.kind == "note" == groups_[-1][0].kind:
                    groups_[-1].append(e)
                else:
                    groups_.append([e])
            if any(len({x.quarter_length() for x in g}) > 1 for g in groups_):
                continue

            def _sdir(e):
                st_ = getattr(e, "src_stem", None)
                if not st_ or not e.src_bbox:
                    return None
                hy = e.src_bbox[1] + e.src_bbox[3] / 2.0
                if st_[1] < hy - 0.8 * il and st_[2] <= hy + 0.8 * il:
                    return "up"
                if st_[2] > hy + 0.8 * il and st_[1] >= hy - 0.8 * il:
                    return "down"
                return None
            # [v7.42] 같은 자리의 머리들이 기둥을 위·아래 따로 내면 진짜 두 성부다 — 화음 한 성부로 모으면 길이 고치기가
            # 엉뚱한 음을 바꿔 '맞음'을 만든다(뭉게구름 14마디: 끝의 8분 A·C♮이 16분 A 둘로 바뀌어 맞음 처리)
            if any(len({d for d in map(_sdir, g) if d}) > 1 for g in groups_ if len(g) > 1):
                continue
            total = sum(g[0].quarter_length() for g in groups_)
            if total > st[2] + 1.5 or total < st[2] - 1.5:
                continue
            v0 = min(e.voice_no for e in els)
            m.elements = [e for e in m.elements if not any(e is d for d in drop)]
            for g in groups_:
                for e in g:
                    e.voice_no = v0
                if len(g) > 1:
                    for e in g:
                        e.chord_group = cg_next
                    cg_next += 1
            if ed.validate(score).get(m.number, ("",))[0] in good:
                score._collapsed_ok = list(getattr(score, "_collapsed_ok", []) or []) + [m.number]
                continue                                   # 바로 맞음
            pending.append((m, snap))
    return pending


def finish_collapse(score, pending):
    """collapse_split_voices의 잠정 마디 중 길이 고치기 뒤에도 안 맞은 것은 원래 성부로 되돌린다. 반환: 알림."""
    from score import editing as ed
    good = ("ok", "anacrusis", "time_change")
    kept = []
    for m, (els0, attrs) in pending:
        if ed.validate(score).get(m.number, ("",))[0] in good:
            kept.append(m.number)
            continue
        m.elements = els0
        for e, vno, cg in attrs:
            e.voice_no, e.chord_group = vno, cg
    return kept


def fix_durations_by_ink(score, gray, staff_groups, blobs=None):
    """[v6.30] 단락 세로줄(겹·끝·도돌이) 뒤 새 단락의 못갖춘마디는 '앞 마디가 모자란 만큼'이 용량이다.
    그보다 길게 읽힌 마디(성가 259번 13마디: 점8분+16분인데 꼬리를 놓쳐 점4분+16분)는 그 용량으로
    '넘침' 검사를 받게 해서 꼬리·빔 근거로 길이를 고친다. 끝나면 용량 표시를 원래대로 돌린다."""
    from score import editing as _ed
    tmp = []
    if getattr(score, "time_sig_known", True):
        ms = sorted(score.measures, key=lambda q: q.number)
        st_all = _ed.validate(score)
        for prv, m in zip(ms, ms[1:]):
            if m.target_capacity is not None or prv.end_barline not in ("double", "repeat_end", "final", "repeat_start"):
                continue
            st = st_all.get(m.number)
            if not st or st[0] != "under" or any(e.kind != "note" for e in m.elements):
                continue
            cap = _ed._capacity_of(score, m)
            pt = prv.quarter_sum(_ed._capacity_of(score, prv))
            need = cap - pt
            if 0 < pt < cap - 0.01 and need > 0.01 and st[1] > need + 0.01:
                tmp.append(m)
                m.target_capacity = need
    pre = []
    st_all = _ed.validate(score)
    for m in score.measures:
        ok_m = (st_all.get(m.number) or ("ok",))[0] in ("ok", "anacrusis", "time_change") \
            and getattr(score, "time_sig_known", True)
        # [v8.21] 검산이 맞아도 버려진 머리가 남은 마디는 본다 — 덧줄에 걸린 C♯4 머리를 D4 2분음표로 읽어 박이 넘치자
        # 뒤 8분음표 둘을 버려 우연히 4박이 된 마디(성가 454번 2·6·10마디)
        if ok_m and not any((getattr(m, "unexplained_heads", None) or {}).values()):
            continue                               # (박자표 없는 곡은 검산이 맞아도 본다 — 성가 195 아멘)
        for e in m.elements:
            if e.kind == "note" and e.duration_base == 2 and not e.is_grace and e.src_bbox \
                    and getattr(e, "chord_group", -1) in (-1, None):
                inner, _r = _head_ink(gray, (e.src_bbox[0], e.src_bbox[1], e.src_bbox[0] + e.src_bbox[2],
                                             e.src_bbox[1] + e.src_bbox[3]))
                if inner < 0.95 and _fix_ledger_half(score, m, e, gray, staff_groups):
                    pre.append(f"{m.number}마디 덧줄 머리 자리·길이(2분→4분)")
    try:
        res = _fix_durations_by_ink_core(score, gray, staff_groups, blobs)
        if pre:
            res = [f"원본 잉크로 확인해 바로잡았습니다: {', '.join(pre)}"] + list(res)
        return res
    finally:
        for m in tmp:
            m.target_capacity = None


def _missing_triplet(score, m, gray, staff_groups, il_of, W, H, fixed):
    """[v7.92] 놓친 셋잇단: 한 보표의 음 셋에 셋잇단 표시(숫자 3)가 원본에 있는데 Audiveris가 셋잇단으로 묶지 못해
    마디 박이 안 맞고, 박을 맞추려 음마다 성부를 쪼갠 경우(데모곡 11마디 — 위 보표의 3이 오선 아래에 있어 놓침).
    한 줄로 이어진(같은 x에 겹친 음이 없는) 보표에서 같은 길이 음 셋 + 그 근처 원본의 숫자 3을 찾아, 셋잇단으로 묶고
    한 성부로 모았을 때 마디가 정확히 맞으면 받아들인다."""
    from omr_bridge import brush as _br
    from score import editing as ed
    grp = (staff_groups or {}).get(m.system) or []
    staffs = sorted({e.staff_no for e in m.elements if e.kind in ("note", "rest")})
    for sn in staffs:
        els = [e for e in m.elements if e.staff_no == sn and e.kind in ("note", "rest") and not e.is_grace]
        if not els or any(e.in_triplet for e in els) or sn - 1 >= len(grp) or any(not e.src_bbox for e in els):
            continue
        il = il_of(m, sn)
        slots = {}
        for e in els:
            k = e.chord_group if (e.kind == "note" and e.chord_group != -1) else id(e)
            slots.setdefault(k, []).append(e)
        seq = sorted(slots.values(), key=lambda g: g[0].src_bbox[0])
        xs = [g[0].src_bbox[0] for g in seq]
        if any(b - a < 0.8 * il for a, b in zip(xs, xs[1:])):
            continue                                    # 같은 자리에 다른 성부가 있는 진짜 다성부 — 건드리지 않음
        ys = grp[sn - 1]
        for i in range(len(seq) - 2):
            win = seq[i:i + 3]
            heads = [g[0] for g in win]
            if len({(h.duration_base, h.dotted, h.kind) for h in heads}) != 1 or heads[0].dotted:
                continue
            xa = int(max(0, win[0][0].src_bbox[0] - il))
            xb = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in win[-1]) + il))
            has3 = False
            for ya, yb in ((ys[0] - 4.5 * il, ys[0] - 0.4 * il), (ys[4] + 0.4 * il, ys[4] + 4.5 * il)):
                ya, yb = int(max(0, ya)), int(min(H, yb))
                if yb - ya > il and xb - xa > il:
                    tp = _br.find_tuplet3(gray[ya:yb, xa:xb] < 140, il)
                    if tp is not None and tp[0] >= 0.85 and xa + 0.15 * (xb - xa) <= xa + tp[1] <= xb - 0.15 * (xb - xa):
                        has3 = True
            if not has3:
                continue
            saved = [(e, e.voice_no, e.in_triplet, e.tup_actual, e.tup_normal) for e in els]
            v0 = min(e.voice_no for e in els)
            for e in els:
                e.voice_no = v0
            for g in win:
                for e in g:
                    e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
            st2 = ed.validate(score).get(m.number)
            if st2 and st2[0] in ("ok", "anacrusis", "time_change"):
                fixed.append(f"{m.number}마디 {sn}번째 보표 셋잇단 복원(원본의 3)")
                return True
            for e, v, t, a_, n_ in saved:
                e.voice_no, e.in_triplet, e.tup_actual, e.tup_normal = v, t, a_, n_
    return False


def _fix_durations_by_ink_core(score, gray, staff_groups, blobs=None):
    """[v3.62] 길이를 잘못 읽어 마디가 '넘침'인 곳을 원본 잉크로 확인해 고친다. 고친 뒤 그 마디가 정확히 맞을
    때만 바꾼다(일괄 검증 — 가톨릭 성가 20곡에서 나온 Audiveris 오인식 유형).
      ① 2분음표인데 머리 속이 꽉 찼다 → 4분음표 (덧줄이 머리를 가로지르는 낮은 C4 등을 빈 머리로 읽음, 54번 7마디)
      ② 겹점인데 머리 오른쪽에 점이 하나뿐 → 점 하나 (붙임줄 끝을 점으로 읽음, 28번 13마디)
      ③ 4분음표인데 기둥 끝 옆에 꼬리 잉크가 있다 → 8분음표 (꼬리가 코드 글자와 겹쳐 놓침, 308번 4마디)
    반환: 알림 문구 목록."""
    from score import editing as ed
    H, W = gray.shape[:2]
    fixed = []

    def il_of(m, sn):
        grp = staff_groups.get(m.system) or []
        if sn - 1 < len(grp):
            ys = grp[sn - 1]
            return (ys[4] - ys[0]) / 4.0
        return None

    def dots_right(e, il):
        x0, y0, w, h = e.src_bbox
        cy = y0 + h / 2.0
        xa, xb = int(x0 + w + 0.1 * il), int(min(W, x0 + w + 1.6 * il))
        ya, yb = int(max(0, cy - 0.75 * il)), int(min(H, cy + 0.45 * il))
        if xb - xa < 3 or yb - ya < 3:
            return None
        reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
        n, _l, st, _c = _ccs(reg, 8)
        return sum(1 for j in range(1, n)
                   if 0.15 * il <= st[j][2] <= 0.6 * il and 0.15 * il <= st[j][3] <= 0.6 * il
                   and abs(st[j][2] - st[j][3]) <= 0.3 * il
                   # 창 가장자리에 걸린 조각은 점이 아니다(16분음표 꼬리 끝이 잘려 점처럼 보임 — 성가 55번 16마디)
                   and st[j][0] > 0 and st[j][1] > 0
                   and st[j][0] + st[j][2] < reg.shape[1] and st[j][1] + st[j][3] < reg.shape[0])

    def flag_ink(e, il):
        st_ = getattr(e, "src_stem", None)
        if not st_:
            return 0.0
        sx, sy0, sy1 = st_
        up = (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (sy0 + sy1) / 2.0     # 머리가 아래 → 기둥 위
        ty = sy0 if up else sy1
        ya, yb = (int(ty), int(ty + 1.8 * il)) if up else (int(ty - 1.8 * il), int(ty))
        xa, xb = int(sx + 0.15 * il), int(sx + 1.0 * il)
        ya, yb, xa, xb = max(0, ya), min(H, yb), max(0, xa), min(W, xb)
        if yb - ya < 3 or xb - xa < 3:
            return 0.0
        return float((gray[ya:yb, xa:xb] < 140).mean())

    free = not getattr(score, "time_sig_known", True) and not getattr(score, "implied_capacity", None)
    for m in score.measures:
        if free:
            # [v3.71] 자유 리듬(박자표 없음)은 마디 길이로 검사할 수 없다 → 머리 속이 확실히 꽉 찬 2분음표만 4분으로
            for e in m.elements:
                if e.kind == "note" and not e.is_grace and e.src_bbox and e.duration_base == 2:
                    inner, _r = _head_ink(gray, (e.src_bbox[0], e.src_bbox[1], e.src_bbox[0] + e.src_bbox[2],
                                                 e.src_bbox[1] + e.src_bbox[3]))
                    if inner >= 0.92:
                        e.duration_base = 4
                        fixed.append(f"{m.number}마디 2분→4분(머리가 꽉 참)")
            continue
        st = ed.validate(score).get(m.number)
        if st and st[0] == "under" and any(e.in_triplet for e in m.elements):
            # [v3.90] 가짜 셋잇단: Audiveris가 없는 셋잇단을 만들어 마디가 '부족'(성가 127번 2마디 — 4분음표 넷 중
            # 셋을 셋잇단으로). 셋잇단을 풀면 마디가 정확히 맞고, 원본에 숫자 3이 없으면 푼다.
            tri = [e for e in m.elements if e.in_triplet]
            for e in tri:
                e.in_triplet = False
            st2 = ed.validate(score).get(m.number)
            has3 = False
            if st2 and st2[0] in ("ok", "anacrusis", "time_change"):
                try:
                    from omr_bridge import brush as _br
                    boxes = [e.src_bbox for e in tri if e.src_bbox]
                    sn_ = tri[0].staff_no
                    il_ = il_of(m, sn_)
                    ys_ = (staff_groups.get(m.system) or [])[sn_ - 1]
                    xa = int(max(0, min(b[0] for b in boxes) - il_))
                    xb = int(min(W, max(b[0] + b[2] for b in boxes) + il_))
                    for ya, yb in ((ys_[0] - 4.5 * il_, ys_[0] - 0.4 * il_), (ys_[4] + 0.4 * il_, ys_[4] + 4.5 * il_)):
                        ya, yb = int(max(0, ya)), int(min(H, yb))
                        if yb - ya > il_ and xb - xa > il_:
                            tp = _br.find_tuplet3(gray[ya:yb, xa:xb] < 140, il_)
                            if tp is not None and tp[0] >= 0.78:      # 코드 글자 'G'가 0.62까지 닮는다(진짜 3은 0.9 이상)
                                has3 = True
                except Exception:
                    has3 = True                           # 확인하지 못하면 건드리지 않는다
            if st2 and st2[0] in ("ok", "anacrusis", "time_change") and not has3:
                fixed.append(f"{m.number}마디 셋잇단 해제(원본에 3이 없음)")
            else:
                for e in tri:
                    e.in_triplet = True
            continue
        if st and st[0] in ("under", "over") and _missing_triplet(score, m, gray, staff_groups, il_of, W, H, fixed):
            continue
        if st and st[0] in ("under", "over"):
            # [v4.20] 오선 밖의 가짜 쉼표 + 그 때문에 갈라진 성부: 가사·글자를 쉼표로 읽어(오선 아래 1칸 넘게 벗어난
            # 쉼표) 둘째 성부를 만들고 진짜 음표 일부를 거기에 넣었다(나무의 노래 3마디). 오선 밖 쉼표를 빼고
            # 한 줄로 모았을 때 마디가 맞으면 받아들인다.
            grp_ = (staff_groups or {}).get(m.system) or []
            ghosts = []
            for e in m.elements:
                if e.kind == "rest" and e.src_bbox and e.staff_no - 1 < len(grp_):
                    ys_ = grp_[e.staff_no - 1]
                    il_ = (ys_[4] - ys_[0]) / 4.0
                    cy_ = e.src_bbox[1] + e.src_bbox[3] / 2.0
                    # [v4.21] 폭이 0.3칸도 안 되는 '쉼표'도 가짜다(세로 실금 조각 — 도레미 송 25마디: 폭 4~5px)
                    if cy_ < ys_[0] - 1.0 * il_ or cy_ > ys_[4] + 1.0 * il_ or e.src_bbox[2] < 0.3 * il_:
                        ghosts.append(e)
            staffs_multi = {e.staff_no for e in m.elements
                            if len({x.voice_no for x in m.elements if x.staff_no == e.staff_no and not x.is_grace}) > 1}
            if ghosts or staffs_multi:
                saved_els = list(m.elements)
                saved_v = [(x, x.voice_no) for x in m.elements]
                for g_ in ghosts:
                    m.elements.remove(g_)
                for sn_ in sorted({e.staff_no for e in m.elements}):
                    try:
                        ed.merge_split_voices(score, m, sn_)
                    except Exception:
                        pass
                if ghosts:
                    # 가짜 쉼표 때문에 갈라진 것이면, 가로로 겹치지 않는(한 줄로 이어지는) 음표들은 한 성부다.
                    # merge_split_voices는 길이가 딱 맞을 때만 모으므로(마디 끝 음표가 빠져 있으면 거절) 직접 모은다.
                    for sn_ in sorted({e.staff_no for e in m.elements}):
                        es_ = sorted((e for e in m.elements if e.staff_no == sn_ and not e.is_grace and e.src_bbox),
                                     key=lambda e: e.src_bbox[0])
                        if len({e.voice_no for e in es_}) < 2 or len(grp_) < sn_:
                            continue
                        il_s = (grp_[sn_ - 1][4] - grp_[sn_ - 1][0]) / 4.0
                        if all(b_.src_bbox[0] - a_.src_bbox[0] > 0.6 * il_s for a_, b_ in zip(es_, es_[1:])):
                            v0 = min(e.voice_no for e in es_)
                            for e in es_:
                                e.voice_no = v0
                st2 = ed.validate(score).get(m.number)
                if st2 and st2[0] == "under" and blobs and ghosts:
                    # [v4.21] 가짜 쉼표를 빼고 모으니 모자란다 → 모자란 만큼이 읽히지 않은 머리로 채워지면 함께 고친다
                    # (도레미 송 3·7·9마디: 가짜 쉼표로 성부를 가르고 마디 끝 8분음표를 버림)
                    recover_dropped_notes(score, blobs, gray, staff_groups, only=m.number)
                    st2 = ed.validate(score).get(m.number)
                if st2 and st2[0] in ("ok", "anacrusis", "time_change"):
                    fixed.append(f"{m.number}마디 " + ("가짜 쉼표 지움 + " if ghosts else "") + "갈라진 성부 모음")
                    continue
                m.elements[:] = saved_els
                for x, v_ in saved_v:
                    x.voice_no = v_
            # [v4.20] 음표 하나뿐인 '셋째 성부' 흡수: 두 성부 보표(합창)에서 Audiveris가 음표 하나를 따로 떼어
            # 셋째 성부로 만들었다(사냥꾼의 합창 16·18마디). 그 음표를 같은 보표의 다른 성부로 옮겼을 때
            # (필요하면 그 성부의 '꼬리 달린 4분음표'를 8분으로 바로잡고) 마디가 맞으면 받아들인다.
            absorbed = False
            for sn_ in sorted({e.staff_no for e in m.elements}):
                vs_ = {}
                for e in m.elements:
                    if e.staff_no == sn_ and not e.is_grace:
                        vs_.setdefault(e.voice_no, []).append(e)
                if len(vs_) < 3:
                    continue
                lones = [es[0] for es in vs_.values() if len(es) == 1 and es[0].kind == "note"]
                for L in lones:
                    for v_to, es_to in vs_.items():
                        if v_to == L.voice_no or len(es_to) < 2:
                            continue
                        old_v = L.voice_no
                        L.voice_no = v_to
                        ok_ = ed.validate(score).get(m.number, ("",))[0] in ("ok", "anacrusis", "time_change")
                        if not ok_:
                            il_q = il_of(m, sn_)
                            for q in es_to:
                                if q.kind == "note" and q.duration_base == 4 and not q.dotted and il_q \
                                        and getattr(q, "beam_group", -1) == -1 and q.src_bbox \
                                        and (flag_ink(q, il_q) >= 0.16 or _flag_strokes(gray, q, il_q) == 1):
                                    q.duration_base = 8
                                    if ed.validate(score).get(m.number, ("",))[0] in ("ok", "anacrusis", "time_change"):
                                        ok_ = True
                                        break
                                    q.duration_base = 4
                        if ok_:
                            fixed.append(f"{m.number}마디 따로 떨어진 음표를 제 성부로 옮김")
                            absorbed = True
                            break
                        L.voice_no = old_v
                    if absorbed:
                        break
                if absorbed:
                    break
            if absorbed:
                continue
            # [v4.20] 없는 점을 읽음: 점음표로 읽혔는데 머리 오른쪽에 점 잉크가 없다. 점을 떼고, 그 때문에 갈라졌던
            # 성부(뒤따르는 쉼표·음표가 다른 성부로 밀려남)를 한 줄로 모았을 때 마디가 맞으면 받아들인다.
            # (나무의 노래 3마디: 2분음표 + 4분쉼표 + 8분 둘을 '점2분 + 8분 / 다른 성부 쉼표 + 8분'으로 읽음)
            done_ = False
            for e in list(m.elements):
                if e.kind != "note" or e.is_grace or not e.src_bbox or not e.dotted \
                        or getattr(e, "double_dot", False) or getattr(e, "chord_group", -1) not in (-1, None):
                    continue
                il = il_of(m, e.staff_no)
                if not il or dots_right(e, il) != 0:
                    continue
                # 성부가 갈라져 있을 때만(한 성부 보표에서는 점을 못 찾았다고 떼지 않는다 — 성가 71번 19마디의
                # 진짜 점8분음표에서 점을 떼어 마디를 '맞춘' 오류가 시험에서 나왔다)
                if len({x.voice_no for x in m.elements if x.staff_no == e.staff_no and not x.is_grace}) < 2:
                    continue
                saved_v = [(x, x.voice_no) for x in m.elements]
                e.dotted = False
                try:
                    ed.merge_split_voices(score, m, e.staff_no)
                except Exception:
                    pass
                st2 = ed.validate(score).get(m.number)
                if st2 and st2[0] in ("ok", "anacrusis", "time_change"):
                    fixed.append(f"{m.number}마디 점 뗌(원본에 점이 없음)")
                    done_ = True
                    break
                e.dotted = True
                for x, v_ in saved_v:
                    x.voice_no = v_
            if done_:
                continue
        if st and st[0] == "under":
            # [v7.32] 빔 묶음 안의 16분인데 기둥 끝 빔이 한 줄뿐 → 8분(성가 83번 5마디: 비스듬한 빔 첫머리에 가사 '주'의
            # 획이 닿아 Audiveris가 빔 두 줄로 셈). 한 음만 바꿔 마디가 딱 맞을 때만.
            _b16 = False
            for e in m.elements:
                if e.kind != "note" or e.is_grace or not e.src_bbox or e.duration_base != 16 \
                        or getattr(e, "beam_group", -1) == -1 or e.in_triplet:
                    continue
                il = il_of(m, e.staff_no)
                if not il or _beam_at_stem(gray, e, il) != 1:
                    continue
                grp_ = [x for x in m.elements if x is e or (getattr(e, "chord_group", -1) != -1
                                                            and getattr(x, "chord_group", -2) == e.chord_group)]
                for x in grp_:
                    x.duration_base = 8
                if ed.validate(score).get(m.number, ("",))[0] in ("ok", "anacrusis", "time_change"):
                    fixed.append(f"{m.number}마디 16분→8분(빔이 한 줄)")
                    _b16 = True
                    break
                for x in grp_:
                    x.duration_base = 16
            if _b16:
                continue
            # [v4.00] 점을 놓침: 머리 오른쪽에 점이 찍혀 있는데 점 없는 음표로 읽혀 마디가 '부족'
            # (성가 74번: 붙임줄이 시작되는 점2분음표의 점). 점을 붙였을 때 마디가 정확히 맞으면 붙인다.
            got = False
            for e in m.elements:                 # 겹점으로 읽었는데 점이 하나(점 + 붙임줄 시작을 겹점으로 — 성가 465번 9마디)
                if e.kind == "note" and not e.is_grace and e.src_bbox and getattr(e, "double_dot", False):
                    il = il_of(m, e.staff_no)
                    if il and dots_right(e, il) == 1:
                        e.double_dot = False
                        st2 = ed.validate(score).get(m.number)
                        if st2 and st2[0] in ("ok", "anacrusis", "time_change"):
                            fixed.append(f"{m.number}마디 겹점→점(점이 하나)")
                            got = True
                            break
                        e.double_dot = True
            if got:
                continue
            for e in m.elements:
                if e.kind != "note" or e.is_grace or not e.src_bbox or e.dotted:
                    continue
                il = il_of(m, e.staff_no)
                if not il or dots_right(e, il) != 1:
                    continue
                group = [x for x in m.elements if x is e or (getattr(e, "chord_group", -1) != -1
                                                              and getattr(x, "chord_group", -2) == e.chord_group)]
                for x in group:
                    x.dotted = True
                st2 = ed.validate(score).get(m.number)
                if st2 and st2[0] in ("ok", "anacrusis", "time_change"):
                    fixed.append(f"{m.number}마디 점 붙임(원본에 점이 있음)")
                    break
                if st2 and st2[0] == "over":
                    # [v7.14] 점과 꼬리를 함께 놓침: 점을 붙이면 넘치고, 꼬리 잉크가 있는 4분음표 하나를 8분으로
                    # 바꾸면 맞는다(나무의 노래 23마디 — Audiveris가 실행마다 점2분의 점과 8분 꼬리를 함께 놓침)
                    ok_q = False
                    for q in m.elements:
                        if q.kind != "note" or q.is_grace or not q.src_bbox or q.duration_base != 4 or q.dotted \
                                or getattr(q, "beam_group", -1) != -1 or any(q is x for x in group):
                            continue
                        il_q = il_of(m, q.staff_no)
                        if not il_q or not (flag_ink(q, il_q) >= 0.16 or _flag_strokes(gray, q, il_q) == 1):
                            continue
                        qg = [x for x in m.elements if x is q or (getattr(q, "chord_group", -1) != -1
                                                                  and getattr(x, "chord_group", -2) == q.chord_group)]
                        for x in qg:
                            x.duration_base = 8
                        if ed.validate(score).get(m.number, ("",))[0] in ("ok", "anacrusis", "time_change"):
                            fixed.append(f"{m.number}마디 점 붙임 + 4분→8분(점과 꼬리를 놓침)")
                            ok_q = True
                            break
                        for x in qg:
                            x.duration_base = 4
                    if ok_q:
                        break
                for x in group:
                    x.dotted = False
            continue
        if not st or st[0] != "over":
            continue
        excess = st[1] - st[2]
        notes = [e for e in m.elements if e.kind == "note" and not e.is_grace and e.src_bbox]
        cands = []
        for e in notes:
            il = il_of(m, e.staff_no)
            if not il:
                continue
            if e.duration_base == 2 and not e.in_triplet:
                inner, _ring = _head_ink(gray, (e.src_bbox[0], e.src_bbox[1], e.src_bbox[0] + e.src_bbox[2],
                                                e.src_bbox[1] + e.src_bbox[3]))
                if inner >= 0.85:
                    cands.append((e, "half_to_quarter"))
            if getattr(e, "double_dot", False):
                if dots_right(e, il) == 1:
                    cands.append((e, "double_to_single"))
            if e.duration_base == 4 and not e.dotted and getattr(e, "beam_group", -1) == -1 \
                    and _flag_strokes(gray, e, il) >= 2:
                # [v4.21] 꼬리가 두 줄인 16분음표를 4분으로 읽음(너의 의미 3·7마디)
                cands.append((e, "quarter_to_sixteenth"))
            if e.duration_base == 4 and flag_ink(e, il) >= 0.16 and getattr(e, "beam_group", -1) == -1:
                cands.append((e, "quarter_to_eighth"))
            elif e.duration_base == 4 and not e.dotted and getattr(e, "beam_group", -1) == -1 \
                    and _beam_at_stem(gray, e, il):
                # [v4.20] 빔으로 이어진 8분음표인데 빔을 놓쳐 4분으로 읽힘(노래로 배우는 음악사 63·66마디)
                cands.append((e, "quarter_to_eighth"))
            # [v4.00] 꼬리가 두 줄인데 8분으로 읽힘(점8분+16분의 16분 — 성가 71번 19·25마디)
            if e.duration_base == 8 and not e.dotted and getattr(e, "beam_group", -1) == -1 \
                    and _flag_strokes(gray, e, il) >= 2:
                cands.append((e, "eighth_to_sixteenth"))
            # [v7.14] 꼬리가 셋인 32분음표를 4분·8분·16분으로 읽음(천재교육 여자의 마음 2·6·12·16마디, Reality 7마디)
            if e.duration_base in (4, 8, 16) and not e.dotted and getattr(e, "beam_group", -1) == -1 \
                    and _flag_base(gray, e, il) == 32:
                cands.insert(0, (e, "to_thirtysecond"))
        for e, kind in cands:
            group = [x for x in m.elements if x is e or (getattr(e, "chord_group", -1) != -1
                                                          and getattr(x, "chord_group", -2) == e.chord_group)]
            saved = [(x, x.duration_base, x.dotted, getattr(x, "double_dot", False)) for x in group]
            for x in group:
                if kind == "half_to_quarter":
                    x.duration_base = 4
                elif kind == "double_to_single":
                    x.double_dot = False
                elif kind in ("eighth_to_sixteenth", "quarter_to_sixteenth"):
                    x.duration_base = 16
                elif kind == "to_thirtysecond":
                    x.duration_base = 32
                else:
                    x.duration_base = 8
            st2 = ed.validate(score).get(m.number)
            if kind == "half_to_quarter" and st2 and st2[0] == "under" and len(group) == 1:
                # [v4.00] 4분으로 바꾸면 모자라지만, 모자란 만큼이 놓친 쉼표로 채워지면 둘 다 고친다
                # (성가 480번 끝 마디: 4분음표 + 8분쉼표를 2분음표 하나로 읽음)
                rr = recover_rests(score, gray, staff_groups, only=m.number)
                if rr:
                    _repitch_by_ink(score, m, e, gray, staff_groups)       # 머리 자리도 다시 본다(덧줄 위 머리)
                    fixed.append(f"{m.number}마디 2분→4분(머리가 꽉 참) + 쉼표")
                    break
            if kind in ("quarter_to_eighth", "eighth_to_sixteenth", "quarter_to_sixteenth", "to_thirtysecond") \
                    and st2 and st2[0] == "under" and blobs:
                # [v4.20] 길이를 줄이면 모자라지만, 모자란 만큼이 '읽히지 않은 머리'로 채워지면 둘 다 고친다
                # (교과서: 16분음표 둘 중 하나를 버리고 앞의 8분을 4분으로 읽어 마디가 16분 하나만큼 넘침 —
                #  나무의 노래 2·4마디, 황금별 5·9·14·21·38마디)
                rr = recover_dropped_notes(score, blobs, gray, staff_groups, only=m.number)
                if rr and ed.validate(score).get(m.number, ("",))[0] in ("ok", "anacrusis", "time_change"):
                    fixed.append(f"{m.number}마디 " + {"quarter_to_eighth": "4분→8분", "eighth_to_sixteenth": "8분→16분",
                                                       "quarter_to_sixteenth": "4분→16분",
                                                       "to_thirtysecond": "→32분"}[kind] + " + 빠진 음표")
                    break
            if st2 and st2[0] in ("ok", "anacrusis", "time_change"):
                label = {"half_to_quarter": "2분→4분(머리가 꽉 참)", "double_to_single": "겹점→점(점이 하나)",
                         "quarter_to_eighth": "4분→8분(꼬리가 있음)",
                         "eighth_to_sixteenth": "8분→16분(꼬리가 두 줄)",
                         "quarter_to_sixteenth": "4분→16분(꼬리가 두 줄)",
                         "to_thirtysecond": "→32분(꼬리가 세 줄)"}[kind]
                fixed.append(f"{m.number}마디 {label}")
                break
            for x, b, d, dd in saved:
                x.duration_base, x.dotted, x.double_dot = b, d, dd
        else:
            # [v4.21] 하나만 고쳐서는 안 맞는 마디: 빔·꼬리 근거가 있는 음표 둘~셋의 길이를 함께 줄이고, 모자라면
            # 읽히지 않은 머리로 채운다(너의 의미 3·7·17·19마디: 빔을 놓쳐 16분을 4분·8분으로 읽고 끝의 16분 둘을 버림).
            import itertools
            hv = []
            for e in notes:
                il = il_of(m, e.staff_no)
                if not il or getattr(e, "chord_group", -1) not in (-1, None):
                    continue
                if e.in_triplet and e.duration_base != 4:
                    continue                          # [v6.72] 셋잇단 4분은 함께 8분으로(성가 510 10·14마디: 빔 놓침)
                lv = _beam_at_stem(gray, e, il)
                if e.dotted:
                    # [v7.32] 점음표는 기둥 끝에 빔이 보일 때만(꼬리 잉크는 점과 헷갈림) — 성가 503번 36마디: 코드 이름
                    # 'D7'과 겹친 빔을 놓쳐 점8분+16분을 점4분+8분으로 읽음(Audiveris는 16분 쪽 갈고리만 찾음)
                    if e.double_dot or e.duration_base not in (4, 8):
                        continue
                    if lv < 1:
                        # 빔이 글자와 겹쳐 기둥 끝에서 안 보이면: 꼬리 획이 보이고 바로 옆 음에 빔(갈고리)이 있을 때
                        nb = [o for o in notes if o is not e and o.src_bbox and abs(o.src_bbox[0] - e.src_bbox[0]) < 4.5 * il
                              and _beam_at_stem(gray, o, il) >= 1]
                        if not (nb and getattr(e, "beam_group", -1) == -1 and _flag_strokes(gray, e, il) >= 1):
                            continue
                    hv.append((e, 8 if e.duration_base == 4 else 16))
                    continue
                nobeam = getattr(e, "beam_group", -1) == -1
                fs_ = _flag_strokes(gray, e, il) if (e.duration_base == 4 and nobeam) else 0
                fb_ = _flag_base(gray, e, il) if (nobeam and e.duration_base in (4, 8, 16) and fs_ != 1) else None
                if e.duration_base == 4 and nobeam and (lv >= 1 or flag_ink(e, il) >= 0.16 or fs_ >= 1):
                    hv.append((e, 32 if fb_ == 32 else (16 if (lv >= 2 or fs_ >= 2) else 8)))
                elif e.duration_base == 8 and (lv >= 2 or (nobeam and _flag_strokes(gray, e, il) >= 2)):
                    hv.append((e, 32 if fb_ == 32 else 16))
                elif e.duration_base == 8 and nobeam and lv == 1:
                    # [v7.32] 빔 갈고리만 찾고 큰 빔을 놓친 16분(갈고리 하나를 8분 꼬리로 셈) — 조합으로 딱 맞을 때만
                    hv.append((e, 16))
                elif e.duration_base == 16 and nobeam and fb_ == 32:          # [v7.13] 32분을 16분으로
                    hv.append((e, 32))
            done_c = False
            if 2 <= len(hv) <= 12:
                # [v6.15] 근거가 있는 음을 한꺼번에 모두 고치는 경우를 먼저(홍보가 7마디: 꼬리 달린 8분음표 8개 중
                # 6개를 4분으로 읽음 — 2~3개 조합으로는 맞출 수 없었다)
                sizes = [len(hv)] + [k for k in (2, 3) if k < len(hv)]
                if len(hv) <= 8:
                    # [v7.32] 한 개 뺀 묶음도(점음표를 후보에 넣으면서 '전부'가 넘쳐 성가 510 10·14마디가 다시 틀렸다)
                    sizes = [len(hv)] + [k for k in range(len(hv) - 1, 1, -1)]
                n_tri = sum(1 for e, _d in hv if e.in_triplet)
                for size in sizes:
                    for combo in itertools.combinations(hv, size):
                        if 0 < sum(1 for e, _d in combo if e.in_triplet) < n_tri:
                            continue                  # 셋잇단은 일부만 바꾸지 않는다
                        saved_c = [(e, e.duration_base) for e, _d in combo]
                        n_before = len(m.elements)
                        for e, d_ in combo:
                            e.duration_base = d_
                        st2 = ed.validate(score).get(m.number)
                        dotted_ = []
                        if st2 and st2[0] == "under":
                            # [v6.15] 줄였더니 모자라면 보이는 셈점부터(나라 12마디: 점8분 + 16분 셋을 4분·4분으로 읽음)
                            dotted_ = _add_visible_dots(m, gray, il_of)
                            st2 = ed.validate(score).get(m.number)
                            if not (st2 and st2[0] in ("ok", "anacrusis", "time_change")):
                                for x in dotted_:
                                    x.dotted = False
                                dotted_ = []
                                st2 = ed.validate(score).get(m.number)
                        if st2 and st2[0] == "under" and blobs:
                            recover_dropped_notes(score, blobs, gray, staff_groups, only=m.number)
                            st2 = ed.validate(score).get(m.number)
                        if st2 and st2[0] in ("ok", "anacrusis", "time_change"):
                            tri_ = sorted([e for e, _d in combo if e.in_triplet and e.duration_base == 8],
                                          key=lambda q: q.src_x or 0)
                            if len(tri_) >= 2:                # [v6.72] 셋잇단 8분은 한 빔으로
                                bg_ = max([getattr(q, "beam_group", -1) or -1 for mm in score.measures
                                           for q in mm.elements] + [0]) + 1
                                for q in tri_:
                                    q.beam_group = bg_
                            fixed.append(f"{m.number}마디 음표 {size}개 길이 줄임(빔·꼬리 확인)"
                                         + (" + 빠진 음표" if len(m.elements) > n_before else "")
                                         + (f" + 점 {len(dotted_)}개" if dotted_ else ""))
                            done_c = True
                            break
                        for e, d0 in saved_c:
                            e.duration_base = d0
                    if done_c:
                        break
        _ = excess
    return [f"원본 잉크로 확인해 길이를 바로잡았습니다: {', '.join(fixed)}"] if fixed else []


def _bent_lines(ink, ys, il):
    """오선 자리 바로 바깥에 가로로 길게 남는 잉크가 있는가(오선이 두껍거나 휘었다)."""
    hw = max(1, int(round(il * 0.12)))
    n = 0
    for ly in ys:
        r = int(round(ly))
        for q in (r - hw - 1, r + hw + 1):
            n += 0 <= q < ink.shape[0] and ink[q].mean() > 0.35
    return n >= 2


def _ts_in(ink, ys, il, mid, min_score, by_col):
    """오선을 지운 띠에서 박자표를 붓과 맞춘다. 반환 (키, 닮음, x0, x1) 또는 None."""
    from omr_bridge import brush
    ink = ink.copy()
    hw = max(1, int(round(il * 0.12)))
    for ly in ys:                                          # 오선 지우기 + 세로로 잇기(붓과 같은 처리)
        r = int(round(ly))
        if not by_col:
            ink[max(0, r - hw):r + hw + 1, :] = 0
            continue
        a, b = max(0, r - int(0.45 * il)), min(ink.shape[0], r + int(0.45 * il) + 1)
        for x in range(ink.shape[1]):
            col = ink[a:b, x]
            d = np.diff(np.concatenate(([0], col, [0])).astype(np.int8))
            for s0, s1 in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                if s1 - s0 <= 0.32 * il and (s0 > 0 or a == 0) and (s1 < b - a or b == ink.shape[0]):
                    ink[a + s0:a + s1, x] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(il * (0.42 if by_col else 0.3))))))
    cols = ink.any(axis=0)
    # 오른쪽부터: 0.3칸 이상 빈 틈으로 나뉜 잉크 덩어리들
    runs, x = [], len(cols) - 1
    gap = max(2, int((0.5 if by_col else 0.3) * il))
    while x >= 0:
        if cols[x]:
            x1 = x
            miss = 0
            while x >= 0 and miss < gap:
                miss = 0 if cols[x] else miss + 1
                x -= 1
            runs.append((x + miss + 1, x1 + 1))
        else:
            x -= 1
    best = None
    for x0, x1 in runs[:3]:                                # 음표에 가까운 것부터 세 덩어리까지
        if mid and x1 - x0 < 0.5 * il:
            continue                                       # 마디선·겹세로줄(가는 세로 막대)
        sub = ink[:, x0:x1] > 0
        yy, xx = np.nonzero(sub)
        if len(xx) < 10:
            continue
        crop = sub[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        sc = brush.match_timesigs(crop, il)
        if not sc:
            continue
        k, v = max(sc.items(), key=lambda kv: kv[1])
        if v >= min_score and (best is None or v > best[1]):
            best = (k, v, x0 + xx.min(), x0 + xx.max())
        if best:
            break
    return best


def detect_time_signature(score, gray, staff_groups, line=None, staff_no=1, min_score=0.78, _sc=None, xrange=None):
    """[v3.80] Audiveris가 박자표를 읽지 못했을 때 원본 그림에서 직접 찾는다(붓의 박자표 비교와 같은 방법).
    첫 줄 첫 보표에서 첫 음표 바로 왼쪽의 잉크 덩어리를 오선을 지우고 박자표 모양(C·₵·숫자 12가지)과 비교한다.
    실사용: 교과서 '아름다운 나라'의 12/8을 놓쳐 박자표 없이 그렸다. 반환 (beats, beat_type, symbol) 또는 None.
    [v7.92] line·staff_no: 다른 줄·보표 머리도 본다(detect_system_time_signatures). _sc: 닮은 정도를 돌려받을 리스트."""
    from omr_bridge import brush
    ms = sorted(score.measures, key=lambda m: m.number)
    if not ms:
        return None
    if line is None:
        line = ms[0].system
    grp = staff_groups.get(line) or []
    if not grp or staff_no - 1 >= len(grp):
        return None
    ys = grp[staff_no - 1]
    il = (ys[4] - ys[0]) / 4.0
    first_m = min((m for m in ms if m.system == line), key=lambda m: m.number, default=None)
    if first_m is None:
        return None
    H, W = gray.shape[:2]
    if xrange is not None:                         # [v8.20] 줄 가운데(마디 앞) 박자표: 마디선 오른쪽~첫 음 왼쪽
        xa, xb = int(max(0, xrange[0])), int(min(W, xrange[1]))
        if xb - xa < 1.0 * il:
            return None
    else:
        firsts = [e.src_bbox[0] for e in first_m.elements if e.src_bbox and e.staff_no == staff_no]
        if not firsts:
            return None
        xb = int(max(0, min(firsts) - 0.4 * il))
        xa = int(max(0, xb - 7.0 * il))
    ya, yb = int(max(0, ys[0] - 0.3 * il)), int(min(H, ys[4] + 0.3 * il))
    if xb - xa < (1.0 if xrange is not None else 2.0) * il:
        return None
    ink = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    best = _ts_in(ink, [ly - ya for ly in ys], il, xrange is not None, min_score, False)
    if best is None and _bent_lines(ink, [ly - ya for ly in ys], il):
        # [v10.80] 저해상도 스캔은 오선이 두껍고 조금씩 휘어 덜 지워진다(사랑의 서약의 C): 열마다 실제 두께대로 지우고 다시
        best = _ts_in(ink, [ly - ya for ly in ys], il, xrange is not None, min_score, True)
    if best is None:
        return None
    best = (best[0], best[1], best[2] + xa, best[3] + xa)
    k = best[0]
    if _sc is not None:
        _sc.append(best[1])
        _sc.append((best[2] + best[3]) / 2.0)       # [v7.96] 원본 박자표 가운데 x(그 자리에 그리려고)
    if k == "ts:common":
        return 4, 4, "common"
    if k == "ts:cut":
        return 2, 2, "cut"
    b, bt = brush.TIMESIGS[k]
    return b, bt, None


def detect_system_time_signatures(score, gray, staff_groups):
    """[v7.92] 줄마다 머리(조표 오른쪽·첫 음 왼쪽)에 찍힌 박자표를 원본에서 읽는다 — Audiveris가 '12'를 숫자로 읽지 못해
    곡 머리·곡 가운데의 12/8을 통째로 놓친 경우(통일비빔밥: 1·17마디의 12/8을 놓쳐 17마디부터 6/8로 읽고, 넘치는
    쉼표·점을 내보내지 않음). 여러 보표 줄은 모든 보표가 같은 박자표로 읽혀야(0.80 이상), 한 보표 줄은 0.82 이상이고
    그 줄 마디 길이가 대부분 그 박자와 맞아야 받아들인다. 반환 {줄 번호: (beats, beat_type, symbol)}."""
    out = {}
    for line in sorted({m.system for m in score.measures}):
        grp = (staff_groups or {}).get(line) or []
        if not grp:
            continue
        if len(grp) > 1:
            scs = [[] for _ in grp]
            dets = [detect_time_signature(score, gray, staff_groups, line=line, staff_no=sn, min_score=0.80,
                                          _sc=scs[sn - 1]) for sn in range(1, len(grp) + 1)]
            if all(d is not None for d in dets) and len({(d[0], d[1]) for d in dets}) == 1:
                out[line] = dets[0]
                _ts_head_x(score, line, {sn: sc_[1] for sn, sc_ in enumerate(scs, 1) if len(sc_) > 1})
            continue
        sc1 = []
        d = detect_time_signature(score, gray, staff_groups, line=line, staff_no=1, min_score=0.82, _sc=sc1)
        if d is None:
            continue
        cap = d[0] * 4.0 / d[1]
        ms_ = [m for m in score.measures if m.system == line]

        def _fit(c):
            return sum(1 for m in ms_ if abs((m.target_capacity or 0) - c) < 0.01
                       or abs(max(list(m.quarter_sum_by_voice(c).values()) or [0]) - c) < 0.01)
        fit = _fit(cap)
        # [v8.26] 지금 흐름의 박자로는 거의 안 맞고 읽은 박자로 더 많이 맞으면 받아들인다 — 첫 줄은 못갖춘마디가 있고
        # 꼬리 놓친 마디가 섞이면 60%를 못 채운다(교과서 첫사랑: Audiveris 6/8 ↔ 원본 12/8, 4마디 중 2마디만 6박)
        cur = (score.beats, score.beat_type)
        for q in sorted(score.measures, key=lambda q: q.number):
            if q.number > ms_[0].number if ms_ else True:
                break
            if q.time_sig_change:
                cur = tuple(q.time_sig_change)
        cap0 = cur[0] * 4.0 / cur[1] if cur[0] and cur[1] else 0
        better = abs(cap0 - cap) > 0.01 and fit >= 2 and fit >= 0.5 * len(ms_) and fit > _fit(cap0)
        if ms_ and (fit >= max(2, 0.6 * len(ms_)) or better):
            out[line] = d
            _ts_head_x(score, line, {1: sc1[1]} if len(sc1) > 1 else {})
    return out


def measure_time_sig_x(score, gray, staff_groups):
    """[v9.30] 줄 머리 박자표 숫자의 가운데 x를 원본 잉크로 다시 잰다 — 국악 박자표(3 / ♩.)는 음표·점까지 넣어 잰 가운데라
    숫자가 0.3~0.5칸 밀려 그려졌고(민요 13곡), 자리를 못 잰 줄은 기본 자리에 그렸다. 윗숫자 두 칸의 잉크 덩어리만 본다.
    지금 자리에서 0.12~0.9칸 벗어났을 때만 고친다. 반환: 고친 줄 수."""
    if gray is None:
        return 0
    H, W = gray.shape[:2]
    hx = getattr(score, "header_x", None) or {}
    n = 0
    line0 = min((m.system for m in score.measures), default=None)
    if line0 is not None and getattr(score, "time_sig_known", True):
        for sn_ in range(1, len((staff_groups or {}).get(line0) or []) + 1):
            hx.setdefault(line0, {}).setdefault(sn_, {})
        score.header_x = hx
    for line, per in hx.items():
        grp = (staff_groups or {}).get(line) or []
        for sn, d in per.items():
            if d is None or sn - 1 >= len(grp):
                continue
            x = d.get("time")
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            if il < 8:
                continue
            est = x is None
            if est and line == line0 and any(m.system == line0 and m.number > min(q.number for q in score.measures)
                                             and getattr(m, "ts_printed", None) for m in score.measures):
                # [v9.44] 박자표가 첫 마디가 아니라 줄 가운데 처음 찍힌 악보(성가 318번: 낭송 마디 뒤 2/4)
                left_ = (d["key"] + d.get("key_w", 0) + 0.2 * il) if d.get("key") is not None else \
                    (d["clef"] + 1.6 * il) if d.get("clef") is not None else None
                fs_ = [e.src_bbox[0] for m in score.measures if m.system == line for e in m.elements
                       if e.src_bbox and e.staff_no == sn]
                if left_ is not None and fs_:
                    rg_ = gray[int(ys[0] + 0.15 * il):int(ys[1] - 0.15 * il), int(left_):int(max(left_, min(fs_) - 0.2 * il))]
                    if rg_.size == 0 or (rg_ < 140).any(axis=0).sum() < 0.3 * il:
                        d["notime"] = 1.0
                        continue
            if est:
                # 자리를 모르는 곡 머리 박자표(국악 박자표 등): 조표 오른쪽 ~ 첫 음 왼쪽에서 찾는다
                if line != line0:
                    continue
                left = (d["key"] + d.get("key_w", 0) + 0.3 * il) if d.get("key") is not None else \
                    (d["clef"] + 1.6 * il) if d.get("clef") is not None else None
                firsts = [e.src_bbox[0] for m in score.measures if m.system == line for e in m.elements
                          if e.src_bbox and e.staff_no == sn]
                if left is None or not firsts or min(firsts) - left < 1.2 * il:
                    continue
                x = min(left + 1.3 * il, (left + min(firsts)) / 2.0)
            y0, y1 = int(ys[0] + 0.12 * il), int(ys[2] - 0.12 * il)
            xa, xb = int(max(0, x - 2.4 * il)), int(min(W, x + 2.4 * il))
            if est:
                xa, xb = int(left), int(min(firsts) - 0.2 * il)
            reg = (gray[y0:y1, xa:xb] < 140).astype(np.uint8)
            if reg.size == 0:
                continue
            ly = int(round(ys[1])) - y0
            lt = max(1, int(round(0.1 * il)))
            clean = reg.copy()
            for c in range(reg.shape[1]):                  # 가운데 줄: 위아래에 잉크가 없는 열만 지운다
                a, b = max(0, ly - lt), min(reg.shape[0], ly + lt + 1)
                if not reg[max(0, a - 1), c] and not reg[min(reg.shape[0] - 1, b), c]:
                    clean[a:b, c] = 0
            cols = clean.any(axis=0)
            runs, st = [], None
            for c, v in enumerate(list(cols) + [False]):
                if v and st is None:
                    st = c
                elif not v and st is not None:
                    runs.append([st, c])
                    st = None
            # 0.35칸 안의 토막은 한 숫자(12의 1과 2)
            mg = []
            for r in runs:
                if mg and r[0] - mg[-1][1] <= 0.35 * il:
                    mg[-1][1] = r[1]
                else:
                    mg.append(list(r))
            cand = [r for r in mg if 0.8 * il <= r[1] - r[0] <= 3.4 * il and r[0] > 0 and r[1] < reg.shape[1]
                    and clean[:, r[0]:r[1]].any(axis=1).sum() >= 1.4 * il]
            if not cand:
                continue
            r = min(cand, key=lambda q: abs(xa + (q[0] + q[1]) / 2.0 - x))
            nx = xa + (r[0] + r[1] - 1) / 2.0
            if est and len(cand) != 1:
                continue
            if est or 0.12 * il <= abs(nx - x) <= 0.9 * il:
                d["time"] = float(nx)
                n += 1
    return n


def measure_midline_ts_x(score, gray, staff_groups):
    """[v9.40] 줄 가운데 박자표(C·2/4 등)의 원본 가운데 x. 자리를 모르면 기본 자리에 그려 0.3칸쯤 밀렸다(성가 030·365번).
    마디선 오른쪽 0.25칸부터 첫 음 왼쪽까지에 박자표 크기 잉크 덩어리가 꼭 하나일 때만. 반환: 잰 수."""
    H, W = gray.shape[:2]
    n = 0
    seen = set()
    for m in sorted(score.measures, key=lambda q: q.number):
        first = m.system not in seen
        seen.add(m.system)
        if first or getattr(m, "ts_src_x", None) is not None or not (m.time_sig_change or m.ts_printed):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd or bd[1] > 1e8:
            continue
        ys = grp[0]
        il = (ys[4] - ys[0]) / 4.0
        fx = [e.src_bbox[0] for e in m.elements if e.src_bbox and e.staff_no == 1]
        xa, xb = int(bd[0] + 0.25 * il), int(min((min(fx) - 0.2 * il) if fx else bd[0] + 5 * il, bd[0] + 6.0 * il))
        if xb - xa < 1.2 * il:
            continue
        rows = np.zeros(H, bool)
        for k in range(4):
            rows[int(ys[k] + 0.15 * il):int(ys[k + 1] - 0.15 * il)] = True
        cols = (gray[rows][:, xa:min(W, xb)] < 140).any(axis=0)
        runs, st = [], None
        for c, v in enumerate(list(cols) + [False]):
            if v and st is None:
                st = c
            elif not v and st is not None:
                if runs and st - runs[-1][1] <= 0.3 * il:
                    runs[-1][1] = c
                else:
                    runs.append([st, c])
                st = None
        big = [r for r in runs if r[1] - r[0] >= 0.9 * il]
        if len(big) == 1 and big[0][1] - big[0][0] <= 3.4 * il and big[0][1] < len(cols):
            m.ts_src_x = float(xa + (big[0][0] + big[0][1] - 1) / 2.0)
            n += 1
    return n


def measure_tuplet_pos(score, gray, staff_groups, missing=False):
    """[v9.30] 셋잇단 '3'의 원본 자리를 재어 첫 음에 적어 둔다(tup_src: 묶음 가운데 x 기준 dx, 숫자 가운데 y) —
    빔 바로 옆 기본 자리에 그려 원본보다 0.5칸쯤 가깝게 그려졌다(성가 312·474-1번). 반환: 잰 수."""
    from . import brush
    from score.model import tuplet_groups
    if gray is None:
        return 0
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for els, _c in tuplet_groups(m.elements):
            els = [e for e in els if e.src_bbox]
            if len(els) < 2 or els[0].tup_actual != 3 or els[0].staff_no - 1 >= len(grp):
                continue
            if missing and getattr(els[0], "tup_src", None):
                continue
            ys = grp[els[0].staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            xa = int(max(0, min(e.src_bbox[0] for e in els) - 0.4 * il))
            xb = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in els) + 0.6 * il))
            tops = [e.src_bbox[1] for e in els] + [e.src_stem[1] for e in els if getattr(e, "src_stem", None)]
            bots = [e.src_bbox[1] + e.src_bbox[3] for e in els] + [e.src_stem[2] for e in els if getattr(e, "src_stem", None)]
            best = None
            for ya, yb in ((min(tops) - 3.2 * il, min(tops) + 0.1 * il), (max(bots) - 0.1 * il, max(bots) + 3.2 * il)):
                ya, yb = int(max(0, ya)), int(min(H, yb))
                if yb - ya < il:
                    continue
                tp = brush.find_tuplet3(gray[ya:yb, xa:xb] < 140, il)
                if not tp or tp[0] < 0.8:                  # [v9.44] 오선·빔에 닿은 '3'(성가 239·111·474-1번)
                    r_ = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                    w_ = cv2.morphologyEx(r_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(1.4 * il), 1)))
                    t2_ = brush.find_tuplet3((r_ & ~w_ & 1) > 0, il)
                    cl_ = cv2.morphologyEx(r_ & ~w_ & 1, cv2.MORPH_CLOSE, np.ones((max(3, int(0.2 * il)), 1), np.uint8))
                    t3_ = brush.find_tuplet3(cl_ > 0, il)
                    t2_ = max([t for t in (t2_, t3_) if t], key=lambda t: t[0], default=None)
                    if t2_ and t2_[0] >= 0.72 and (not tp or t2_[0] > tp[0]):
                        tp = (max(0.8, t2_[0]),) + tuple(t2_[1:])
                if tp and tp[0] >= 0.8 and abs(tp[1] - (xb - xa) / 2.0) <= 0.25 * (xb - xa) \
                        and (best is None or tp[0] > best[0]):
                    best = (tp[0], xa + tp[1], ya + tp[2])
            if best is None:
                # [v9.62] 양옆에 괄호 선이 있으면 조금 덜 닮은 숫자도 받는다(성가 057번 6마디: 기울어진 괄호와 큰 코드 글자 옆 0.68)
                for ya, yb in ((min(tops) - 3.2 * il, min(tops) + 0.1 * il), (max(bots) - 0.1 * il, max(bots) + 3.2 * il),
                               (ys[0] - 4.2 * il, ys[0] - 0.1 * il)):              # [v9.71] 오선 위(109120cd 20마디)
                    ya, yb = int(max(0, ya)), int(min(H, yb))
                    if yb - ya < il:
                        continue
                    ink_ = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                    tp = brush.find_tuplet3(ink_ > 0, il)
                    if not tp or tp[0] < 0.62 or abs(tp[1] - (xb - xa) / 2.0) > 0.25 * (xb - xa):
                        continue
                    nn, _lb, stt, _c2 = _ccs(ink_, 8)
                    ln = [stt[j] for j in range(1, nn) if stt[j][2] >= 0.6 * il and stt[j][3] <= 1.2 * il
                          and stt[j][4] <= 0.32 * il * stt[j][2] and abs(stt[j][1] + stt[j][3] / 2.0 - tp[2]) < 1.2 * il]
                    lf_ = any(0 <= tp[1] - (q[0] + q[2]) <= 1.6 * il for q in ln)
                    rt_ = any(0 <= q[0] - tp[1] <= 1.6 * il for q in ln)
                    if lf_ and rt_:
                        best = (tp[0], xa + tp[1], ya + tp[2])
                        break
            if best is None:                               # [v9.70] 음에서 멀리(오선 위 5칸까지) 찍힌 또렷한 3(그리운 금강산 22마디)
                ya, yb = int(max(0, ys[0] - 5.2 * il)), int(max(1, min(tops) + 0.1 * il))
                tp = brush.find_tuplet3(gray[ya:yb, xa:xb] < 140, il) if yb - ya > il else None
                if tp and tp[0] >= 0.88 and abs(tp[1] - (xb - xa) / 2.0) <= 0.25 * (xb - xa):
                    best = (tp[0], xa + tp[1], ya + tp[2])
            if best is None:
                continue
            gx = sum(e.src_bbox[0] + e.src_bbox[2] / 2.0 for e in els) / len(els)
            hy = els[0].src_bbox[1] + els[0].src_bbox[3] / 2.0
            els[0].tup_src = (float(best[1] - gx), float(best[2] - hy))
            # [v9.40] 괄호의 기울기: 숫자 왼쪽·오른쪽의 납작한 선이 얼마나 기울었나(성가 214번 2마디)
            sl = []
            for a_, b_ in ((xa, best[1] - 0.8 * il), (best[1] + 0.8 * il, xb + 0.4 * il)):
                a_, b_ = int(max(0, a_)), int(min(W, b_))
                y0_, y1_ = int(max(0, best[2] - 1.4 * il)), int(min(H, best[2] + 1.4 * il))
                if b_ - a_ < 0.8 * il or y1_ <= y0_:
                    continue
                nn, lab, stt, _c2 = _ccs((gray[y0_:y1_, a_:b_] < 140).astype(np.uint8), 8)
                for j in range(1, nn):
                    if stt[j][2] >= 0.6 * (b_ - a_) and stt[j][4] <= 0.45 * il * stt[j][2]:
                        yy, xx = np.nonzero(lab == j)
                        top = np.array([yy[xx == c].min() for c in np.unique(xx)], float) if best[2] < hy else \
                            np.array([yy[xx == c].max() for c in np.unique(xx)], float)
                        ux = np.unique(xx).astype(float)
                        if len(ux) >= 8:
                            q = slice(int(0.1 * len(ux)), max(int(0.9 * len(ux)), int(0.1 * len(ux)) + 4))
                            sl.append(float(np.polyfit(ux[q], top[q], 1)[0]))
            if sl and max(sl) - min(sl) <= 0.06 and abs(sum(sl) / len(sl)) <= 0.6:
                els[0].tup_slope = sum(sl) / len(sl)
            # [v9.60] 괄호 양 끝의 원본 x(봄이 오면 15마디: 끝이 마지막 머리보다 오른쪽) — 첫 음·끝 음 머리 가운데 기준
            ex = []
            for a_, b_, right in ((int(max(0, xa - 1.2 * il)), int(best[1] - 0.6 * il), False),
                                  (int(best[1] + 0.6 * il), int(min(W, xb + 1.2 * il)), True)):
                y0_, y1_ = int(max(0, best[2] - 1.4 * il)), int(min(H, best[2] + 1.4 * il))
                nn, _lb, stt, _c2 = _ccs((gray[y0_:y1_, a_:b_] < 140).astype(np.uint8), 8) if b_ - a_ > il else (0, None, [], None)
                q = [stt[j] for j in range(1, nn) if stt[j][2] >= 0.8 * il and stt[j][3] <= 1.6 * il
                     and stt[j][4] <= 0.35 * il * stt[j][2] and stt[j][0] > 0 and stt[j][0] + stt[j][2] < b_ - a_]
                if len(q) == 1:
                    o_ = max(els, key=lambda e: e.src_bbox[0]) if right else els[0]
                    ex.append(float(a_ + (q[0][0] + q[0][2] - 1 if right else q[0][0]) - (o_.src_bbox[0] + o_.src_bbox[2] / 2.0)))
            if len(ex) == 2 and all(abs(v) <= 1.6 * il for v in ex):
                els[0].tup_ext = tuple(ex)
            n += 1
    return n


def find_missed_barlines(score, gray, staff_groups):
    """[v9.40] Audiveris가 놓친 마디선 — 두 마디가 하나로 합쳐져 박이 두 배가 되고, 넘친 음을 버려 '맞음'으로 보였다
    (노래로 배우는 음악사 14마디, 10월의 어느 멋진 날에 31마디). 모든 보표에서 맨 윗줄~맨 아랫줄에 딱 맞게 이어진 세로획
    (위아래로 더 뻗지 않음 = 기둥이 아님)이고, 양옆 칸에 머리·빔이 붙어 있지 않으며(이음줄이 스치는 한 칸은 허용), 굵기가
    이 곡의 다른 마디선과 비슷한 것. 반환 [(마디 번호, 줄, x)]."""
    H, W = gray.shape[:2]
    ink = gray < 140
    out = []

    def width_at(x, ys):
        """x 근처 세로획의 굵기(칸 가운데에서 잰 값의 중앙값)"""
        ws = []
        il = (ys[4] - ys[0]) / 4.0
        for k in range(4):
            y = int((ys[k] + ys[k + 1]) / 2.0)
            row = ink[y, int(max(0, x - 0.6 * il)):int(min(W, x + 0.6 * il)) + 1]
            ws.append(int(row.sum()))
        return sorted(ws)[1]
    ref = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if grp and bd and bd[1] < 1e8 and m.end_barline == "normal":
            ref.append(width_at(bd[1], grp[0]))
    ref = sorted(w for w in ref if w > 0)
    if not ref:
        return []
    ref_w = ref[len(ref) // 2]
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd or bd[1] > 1e8:
            continue
        il = (grp[0][4] - grp[0][0]) / 4.0
        if il < 8:
            continue
        xs_e = [e.src_bbox[0] + e.src_bbox[2] / 2.0 for e in m.elements if e.src_bbox and not e.is_grace]
        if not xs_e:
            continue
        cand = None
        for ys in grp:
            t, b = int(round(ys[0])), int(round(ys[4]))
            xa, xb = int(max(bd[0] + 1.5 * il, min(xs_e) + 0.8 * il)), int(min(W - 3, bd[1] - 1.2 * il))
            if xb <= xa:
                cand = None
                break
            full = ink[t:b + 1, xa:xb].mean(axis=0) >= 0.97
            xs = []
            for x in (np.nonzero(full)[0] + xa):
                if len(grp) == 1:
                    up = ink[max(0, t - int(0.6 * il)):max(1, t - int(0.15 * il)), x - 1:x + 2].any(axis=1)
                    dn = ink[b + int(0.15 * il) + 1:b + int(0.6 * il) + 1, x - 1:x + 2].any(axis=1)
                    if (up.size and up.mean() > 0.65) or (dn.size and dn.mean() > 0.65):
                        continue                           # 이음줄이 스치는 정도(반 넘게 비어 있음)는 기둥이 아니다
                xs.append(int(x))
            cand = set(xs) if cand is None else {x for x in cand if any(abs(x - y) <= 2 for y in xs)}
            if not cand:
                break
        if not cand:
            continue
        runs = []
        for x in sorted(cand):
            if runs and x - runs[-1][1] <= 2:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        for a, b_ in runs:
            wd = b_ - a + 1
            if wd > max(2.0 * ref_w, ref_w + 2) or wd < 0.4 * ref_w:
                continue
            ok = True
            for ys in grp:
                for side in ((int(a - 0.4 * il), a - 1), (b_ + 2, int(b_ + 0.4 * il) + 1)):
                    v = [float(ink[int(ys[k] + 0.2 * il):int(ys[k + 1] - 0.2 * il), side[0]:side[1]].mean()) for k in range(4)]
                    hit = [q for q in v if q > 0.1]
                    if len(hit) > 1 or (hit and hit[0] > 0.4):
                        ok = False
            cx = (a + b_) / 2.0
            if ok and any(x < cx - 0.6 * il for x in xs_e):
                out.append((m.number, m.system, cx))
    return out


def insert_missed_barlines(ctx, barlines, found):
    """[v9.40] 찾은 마디선을 줄의 마디선 목록에 넣고, 마디 번호로 적힌 정보(박자표·조표 바뀜 등)를 한 칸씩 민다."""
    rec = ctx.get("recognition") or {}
    mi = ctx.get("measure_info") or {}

    def shift(d, k):
        if not isinstance(d, dict):
            return d
        o = {}
        for key, v in d.items():
            if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], int):
                o[(key[0], key[1] + 1 if key[1] > k else key[1])] = v
            elif isinstance(key, int):
                o[key + 1 if key > k else key] = v
            else:
                o[key] = v
        return o
    for num, line, x in sorted(found, key=lambda t: (-t[0], -t[2])):
        barlines[line] = sorted(list(barlines.get(line) or []) + [float(x)])
        for name in ("time_sig_changes", "key_changes", "time_printed", "time_symbols"):
            if rec.get(name):
                rec[name] = shift(rec[name], num)
        if isinstance(rec.get("time_header_missing"), int) and rec["time_header_missing"] > num:
            rec["time_header_missing"] += 1
        sc = mi.get("sys_capacity")
        if isinstance(sc, dict):
            mi["sys_capacity"] = {(kk[0], kk[1] + 1) if isinstance(kk, tuple) and kk[1] > num else kk: v
                                  for kk, v in sc.items()}
    return len(found)


def reconcile_barlines(score, barlines):
    """[v9.20] 박자표 '12'의 '1' 같은 세로획을 마디선으로 읽으면 그 줄의 마디선 수가 마디 수보다 많아져, 줄 전체의
    마디선이 기본 자리로 밀려 그려졌다(첫사랑 마지막 줄). 모든 마디의 끝과 짝이 맞는 마디선만 남기고, 그 가짜 마디선에서
    시작하던 마디의 왼쪽 끝을 앞 마디 끝으로 당긴다. 반환: 뺀 마디선 수."""
    if not isinstance(barlines, dict):
        return 0
    n = 0
    by_sys = {}
    for m in score.measures:
        by_sys.setdefault(m.system, []).append(m)
    for line, xs in list(barlines.items()):
        ms = sorted(by_sys.get(line, []), key=lambda q: q.number)
        if not xs or len(xs) <= len(ms) or not ms:
            continue
        ends = [getattr(m, "_src_bounds", None) for m in ms]
        if any(b is None or b[1] > 1e8 for b in ends):
            continue
        keep = []
        for b in ends:
            x = min(xs, key=lambda v: abs(v - b[1]))
            if abs(x - b[1]) > 4:
                keep = None
                break
            keep.append(x)
        if not keep or len(set(keep)) != len(ms):
            continue
        extra = [x for x in xs if x not in keep and x > keep[0]]
        if len(xs) - len(keep) != len(extra):
            continue                                       # 줄 머리 마디선은 그대로 둔다
        for a, b in zip(ms, ms[1:]):
            if any(abs(b._src_bounds[0] - x) <= 4 for x in extra):
                b._src_bounds = (a._src_bounds[1],) + tuple(b._src_bounds[1:])
        barlines[line] = keep
        n += len(extra)
    return n


def detect_midline_time_signatures(score, gray, staff_groups):
    """[v8.20] 줄 가운데 마디 앞(마디선 바로 오른쪽 ~ 그 마디 첫 기호 왼쪽)에 찍힌 박자표를 원본에서 읽는다 —
    Audiveris가 줄 가운데 박자 바뀜(첫눈 오는 날 만나자 4마디 겹세로줄 뒤 6/4)을 놓치면 그 마디를 앞 박자로 보고
    넘치는 음(2분음표 둘)을 버려 '박이 맞는데 원본과 다른' 마디가 된다.
    여러 보표 줄은 모든 보표가 같은 박자로(0.80 이상), 한 보표 줄은 0.84 이상. 반환 {마디 번호: (beats, beat_type, symbol, 가운데 x)}."""
    out = {}
    ms = sorted(score.measures, key=lambda m: m.number)
    first_of = {}
    for m in ms:
        first_of.setdefault(m.system, m.number)
    for m in ms:
        if first_of.get(m.system) == m.number:
            continue                                   # 줄 머리는 detect_system_time_signatures가 본다
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd or bd[1] > 1e8:
            continue
        dets, xs = [], []
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            firsts = [e.src_bbox[0] for e in m.elements if e.src_bbox and e.staff_no == sn]
            # 마디 첫 기호(조표 바뀜·임시표 덩어리가 앞에 있으면 그 왼쪽까지)
            x_end = (min(firsts) - 0.3 * il) if firsts else (bd[0] + 6.0 * il)
            # Audiveris가 박자표 숫자를 머리로 읽어 둔 경우(첫눈 4마디: '6'을 2분음표로) 그 '음'이 첫 기호가 되므로
            # 마디선에서 3칸까지는 늘 본다 — 진짜 음 덩어리는 박자표 모양과 닮지 않아 걸리지 않는다
            x_end = min(max(x_end, bd[0] + 3.0 * il), bd[0] + 8.0 * il)
            sc_ = []
            d = detect_time_signature(score, gray, staff_groups, line=m.system, staff_no=sn,
                                      min_score=0.80 if len(grp) > 1 else 0.84, _sc=sc_,
                                      xrange=(bd[0] + 0.15 * il, x_end))
            dets.append(d)
            if len(sc_) > 1:
                xs.append(sc_[1])
        if dets and all(d is not None for d in dets) and len({(d[0], d[1]) for d in dets}) == 1:
            out[m.number] = (dets[0][0], dets[0][1], dets[0][2], (sum(xs) / len(xs)) if xs else None)
    return out


def _ts_head_x(score, line, xs):
    """[v7.96] 줄 머리 박자표의 원본 가운데 x를 기록(score.header_x[줄][보표]["time"]) — 그 자리에 그린다.
    Audiveris가 박자표를 읽었으면 이미 있으니 덮지 않는다."""
    if not xs:
        return
    hx = getattr(score, "header_x", None)
    if hx is None:
        hx = {}
        score.header_x = hx
    for sn, x in xs.items():
        d = hx.setdefault(line, {}).setdefault(sn, {})
        if d.get("time") is None:
            d["time"] = float(x)


def apply_system_time_signatures(score, dets, printed=None, mids=None):
    """[v7.92] 줄 머리에서 읽은 박자표(detect_system_time_signatures)를 박자 흐름에 넣는다.
    Audiveris가 찍힌 것으로 내보낸 박자표(printed)가 있는 마디는 손대지 않고 그것을 따른다(기호 C·₵ 등도 그대로).
    읽은 값이 지금 흐름과 다른 줄이 하나라도 있을 때만 움직인다 — 곡 머리가 다르면 score.beats를, 줄 머리에서
    앞과 달라지면 그 줄 첫 마디에 박자 바뀜을 넣는다. 반환: 알림 문구 목록."""
    if not (dets or mids) or not score.measures:
        return []
    printed = {int(n): (int(v[0]), int(v[1])) for n, v in (printed or {}).items()}
    ms = sorted(score.measures, key=lambda m: m.number)
    first_of = {}
    for m in ms:
        first_of.setdefault(m.system, m.number)
    mine = {}
    for line, d in (dets or {}).items():
        n = first_of.get(line)
        if n is not None and n not in printed:
            mine[n] = (int(d[0]), int(d[1]), d[2])
    # [v8.20] 줄 가운데 마디 앞 박자표
    for n, d in (mids or {}).items():
        if n not in printed and n not in mine:
            mine[n] = (int(d[0]), int(d[1]), d[2])
            mm = next((q for q in ms if q.number == n), None)
            if mm is not None and d[3] is not None:
                mm.ts_src_x = float(d[3])
    cur, flow = (score.beats, score.beat_type), {}
    for m in ms:
        if m.time_sig_change:
            cur = tuple(m.time_sig_change)
        flow[m.number] = cur
    for n in (mids or {}):                                 # [v9.40] 값은 그대로인데 다시 찍힌 C·4/4(성가 035번 14마디)
        mm = next((q for q in ms if q.number == n), None)
        if mm is not None and n in mine and flow.get(n) == (mine[n][0], mine[n][1]) and not mm.time_sig_change:
            mm.ts_printed = (mine[n][0], mine[n][1], mine[n][2])
    for n, t in printed.items():                           # [v9.44] Audiveris가 읽은 줄 가운데 같은 값(성가 318번 2마디)
        mm = next((q for q in ms if q.number == n), None)
        if mm is not None and first_of.get(mm.system) != n and not mm.time_sig_change \
                and flow.get(n) == t and not getattr(mm, "ts_printed", None):
            mm.ts_printed = (t[0], t[1], None)
    if all(flow.get(n) == (t[0], t[1]) for n, t in mine.items()):
        return []
    done, changed_lines = [], set()
    running = None
    for m in ms:
        if m.number in mine:
            t = mine[m.number]
            tv = (t[0], t[1])
            if running is None and m is ms[0]:
                if tv != (score.beats, score.beat_type):
                    score.beats, score.beat_type = tv
                    score.time_sig_known = True
                    changed_lines.add(m.system)
                    done.append(f"{m.number}마디 {tv[0]}/{tv[1]}(곡 머리)")
                    m.ts_printed = (tv[0], tv[1], t[2])
            elif tv != running:
                if tuple(m.time_sig_change or ()) != tv:
                    done.append(f"{m.number}마디 {tv[0]}/{tv[1]}")
                    changed_lines.add(m.system)
                    m.ts_printed = (tv[0], tv[1], t[2])
                m.time_sig_change = tv
            running = tv
        elif m.number in printed:
            tv = printed[m.number]
            if running is not None and tv != running and not m.time_sig_change:
                m.time_sig_change = tv           # 곡 머리를 바꿔서 생긴 바뀜(통일비빔밥 9마디 6/8)
                changed_lines.add(m.system)
            running = tv
        else:
            if m.time_sig_change:
                running = tuple(m.time_sig_change)
            elif running is None:
                running = (score.beats, score.beat_type)
    cur = (score.beats, score.beat_type)
    for m in ms:
        if m.time_sig_change:
            cur = tuple(m.time_sig_change)
        cap = cur[0] * 4.0 / cur[1]
        if m.target_capacity is not None and abs(m.target_capacity - cap) > 0.01 and m.system in changed_lines:
            m.target_capacity = None
    return done


def recover_accidentals(score, gray, staff_groups, _dbg=None):
    """[v3.90] 머리 왼쪽에 임시표(♯ ♭ ♮)가 찍혀 있는데 Audiveris가 읽지 않은 음표에 임시표를 넣는다.
    (성가 62번: 제자리표 둘, 55번: 올림표 하나 — 음높이가 반음 틀린 채로 나오고 있었다)
    머리 바로 왼쪽 잉크에서 오선을 걷어 내고 글꼴 모양과 맞춰, 충분히 닮았을 때만(0.80 이상, 2위와 차이 0.10 — 실측 0.92~0.99).
    같은 마디 뒤쪽의 같은 음에도 이어서 적용. 반환: 알림 문구 목록."""
    from . import brush
    H, W = gray.shape[:2]
    ALT = {"sharp": 1, "flat": -1, "natural": 0}
    done = []
    for m in sorted(score.measures, key=lambda q: q.number):
        grp = (staff_groups or {}).get(m.system)
        if not grp:
            continue
        els = sorted((e for e in m.elements if e.kind == "note" and e.src_bbox and not e.is_grace
                      and not getattr(e, "synthetic_rest", False)), key=lambda e: e.src_x)
        for e in els:
            if e.accidental or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            il = il * (getattr(e, "cue", None) or 1.0)     # [v9.70] 작게 찍힌 음은 임시표도 작다(뭉게구름 12마디)
            x0, y0, w, h = e.src_bbox
            cy = y0 + h / 2.0
            xa, xb = int(max(0, x0 - 1.55 * il)), int(x0 - 0.08 * il)
            ya, yb = int(max(0, cy - 2.0 * il)), int(min(H, cy + 1.7 * il))
            if xb - xa < 0.8 * il or yb - ya < 2 * il:
                continue
            # 다른 음표 머리·기둥이 이 자리에 있으면 건너뜀
            # [v7.43] 앞 음표의 머리가 창 왼쪽에 걸리기만 하면 창을 그 오른쪽부터로 좁혀 본다(뭉게구름 14마디: 16분 화음
            # 바로 뒤 A♯ — 창이 앞 머리에 걸려 통째로 건너뛰었다)
            near_ = [o for o in m.elements if o is not e and o.src_bbox and o.src_bbox[0] + o.src_bbox[2] > xa - 0.3 * il
                     and o.src_bbox[0] < xb and abs((o.src_bbox[1] + o.src_bbox[3] / 2.0) - cy) < 3.5 * il]
            # [v9.71] 같은 자리에 선 다른 성부의 음(크기가 달라 왼쪽 끝만 조금 다름)은 가로막는 앞 음이 아니다(교과서 69133501 12마디 ♯)
            same_ = [o for o in near_ if abs(o.src_bbox[0] - x0) < 0.35 * il]
            if same_:
                near_ = [o for o in near_ if o not in same_]
                xb = min([xb] + [int(o.src_bbox[0] - 0.02 * il) for o in same_])
                xa = min(xa, int(xb - 1.3 * il))
            if near_:
                if any(o.src_bbox[0] >= xa - 0.3 * il and o.src_bbox[0] + o.src_bbox[2] > xb - 0.9 * il for o in near_):
                    continue
                xa = int(max(o.src_bbox[0] + o.src_bbox[2] for o in near_) + 0.12 * il)
                xb = int(x0 + 0.12 * il)                    # 임시표가 머리 상자에 살짝 걸려도 담는다(머리 조각은 아래에서 뺌)
                if xb - xa < 0.8 * il:
                    continue
            reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            # 오선·덧줄 걷어 내기: 가로로 긴 얇은 줄(세로 두께 0.25칸 이하)
            hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.2 * il)), 1))
            wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, hk)
            vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(2, int(0.28 * il))))
            thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, vk)
            clean = reg & ~(wide & ~thick & 1)
            n, lab, st, _c = _ccs(clean, 8)
            keep = np.zeros_like(clean)
            for j in range(1, n):
                bx, by, bw, bh, ar = st[j]
                if ar < 0.03 * il * il:
                    continue
                if bx == 0 and bh > 1.2 * il and bw < 0.3 * il:      # 창 왼쪽 끝에 걸린 세로줄(마디선·앞 기둥)
                    continue
                if (by == 0 or by + bh >= clean.shape[0]) and bw < 0.4 * il and bh < clean.shape[0] - 2 and n > 2:
                    continue                                # [v9.71] 창 위·아래 끝에 걸린 앞 꼬리 끝(3c658e49 14마디)·마디선 조각(10월 32마디)
                if bh >= clean.shape[0] - 2 and bw < 0.35 * il:      # [v9.40] 창을 위아래로 꿰뚫는 세로줄 = 마디선
                    continue
                if near_ and bx == 0:                       # [v7.43] 좁힌 창: 왼쪽 끝에 걸린 것은 앞 음표의 꼬리·머리
                    continue
                if near_ and xa + bx >= x0 - 0.1 * il:      # 이 음 머리의 왼쪽 조각
                    continue
                if bx == 0 and bw < 0.6 * il and bh < 2.1 * il:   # [v9.20: 1.6→2.1칸, 꼬리 끝에 ♯이 가려짐] [v7.43] 창 왼쪽에 걸린 앞 음표 꼬리 끝(뭉게구름 14 ♮)
                    continue
                keep[lab == j] = 1
            yy, xx = np.nonzero(keep)
            if len(xx) < 0.25 * il * il:
                continue
            bx0, bx1, by0, by1 = xx.min(), xx.max(), yy.min(), yy.max()
            bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
            if not (1.7 * il <= bh <= 3.4 * il and 0.5 * il <= bw <= 1.35 * il):
                continue
            if bx0 == 0 or by0 == 0 or by1 == keep.shape[0] - 1:        # 창 밖으로 이어지는 것은 임시표가 아니다
                continue
            sc = brush.match_templates(reg[by0:by1 + 1, bx0:bx1 + 1].astype(bool), il)
            sc3 = sorted(((sc.get(k, 0.0), k) for k in ALT), reverse=True)
            if _dbg is not None:
                _dbg.append((m.number, e.step, e.octave, [(round(v, 2), k) for v, k in sc3], (bw / il, bh / il)))
            # [v9.71] 0.9 넘게 또렷하면 차이 0.06까지(69133501 12마디: ♯ 0.93, ♮ 0.85 — 0.6칸 폭의 좁은 ♯)
            if sc3[0][0] < 0.80 or sc3[0][0] - sc3[1][0] < (0.06 if sc3[0][0] >= 0.90 else 0.10):
                continue
            kind = sc3[0][1]
            if e.alter == ALT[kind]:
                # 음높이는 이미 맞다 — 표시만 빠진 경우. [v8.20] 제1원칙: 원본에 또렷이 찍힌(0.85 이상) 친절 임시표
                # (조표 바로 뒤 ♮ 등 — 첫눈 오는 날 만나자 35마디)는 표시로 넣는다. 음높이·뒤 음은 건드리지 않는다.
                if sc3[0][0] >= 0.85 and sc3[0][0] - sc3[1][0] >= 0.15:
                    e.accidental = kind
                    e.acc_dx = float((xa + (bx0 + bx1) / 2.0) - (x0 + w / 2.0))
                    done.append(f"{m.number}마디 {e.step}{ {1: '♯', -1: '♭', 0: '♮'}[ALT[kind]] }(표시)")
                continue
            old = e.alter
            e.alter, e.accidental = ALT[kind], kind
            e.acc_recovered = True                      # [v8.20] Audiveris가 모르는 임시표(뒤 음의 alter는 Audiveris 값 그대로)
            e.acc_dx = float((xa + (bx0 + bx1) / 2.0) - (x0 + w / 2.0))
            for o in els:
                if (o.src_x > e.src_x and o.staff_no == e.staff_no and o.step == e.step and o.octave == e.octave
                        and not o.accidental and o.alter == old):
                    o.alter = ALT[kind]
            done.append(f"{m.number}마디 {e.step}{ {1: '♯', -1: '♭', 0: '♮'}[ALT[kind]] }")
    return ([f"원본에 찍혀 있는데 읽히지 않은 임시표를 넣었습니다: " + ", ".join(done[:12])
             + (" …" if len(done) > 12 else "")] if done else [])


def recover_breath_marks(score, gray, staff_groups, _dbg=None):
    """[v3.90] 오선 바로 위의 숨표(,)를 찾아 그 앞 음표에 붙인다(Audiveris는 숨표를 읽지 않는다 — 성가 17번).
    오선 위 2칸 띠에서 혼자 떨어져 있는 쉼표 모양(폭 0.3~0.8칸, 높이 0.6~1.3칸)만, 글꼴 숨표와 0.72 이상 닮을 때."""
    from . import brush
    H, W = gray.shape[:2]
    done = 0
    by_sys = {}
    for m in score.measures:
        by_sys.setdefault(m.system, []).append(m)
    for sid, grp in (staff_groups or {}).items():
        for si, ys in enumerate(grp):
            il = (ys[4] - ys[0]) / 4.0
            ya, yb = int(max(0, ys[0] - 2.2 * il)), int(ys[0] - 0.12 * il)
            if yb - ya < il:
                continue
            band = (gray[ya:yb] < 140).astype(np.uint8)
            n, lab, st, _c = _ccs(band, 8)
            notes = [(e, e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0)
                     for m in by_sys.get(sid, []) for e in m.elements
                     if e.kind == "note" and e.src_bbox and e.staff_no == si + 1 and not e.is_grace]
            if not notes:
                continue
            for j in range(1, n):
                bx, by, bw, bh, ar = (int(v) for v in st[j])
                if not (0.3 * il <= bw <= 0.8 * il and 0.6 * il <= bh <= 1.3 * il):
                    continue
                if by == 0:
                    continue
                need_ = 0.72
                if by + bh >= band.shape[0]:
                    # [v9.70] 줄 끝 마디선에 끝이 닿은 숨표(즐거운 봄 12마디) — 마디선 위이고 닿은 폭이 가늘 때만
                    bar_ = any(b_ and b_[1] < 1e8 and abs(bx + bw / 2.0 - b_[1]) < 0.9 * il
                               for b_ in (getattr(m, "_src_bounds", None) for m in by_sys.get(sid, [])))
                    if (lab[by + bh - 1, bx:bx + bw] == j).sum() > 0.35 * il:
                        continue
                    need_ = 0.72 if bar_ else 0.8          # [v9.98] 꼬리 끝이 오선 첫 줄에 닿은 숨표(첫사랑 6곳) — 모양이 또렷할 때
                # 혼자 떨어져 있어야 한다(글자·코드 이름의 일부가 아님)
                px, py = int(0.7 * il), int(0.3 * il)
                nb = band[max(0, by - py):by + bh + py, max(0, bx - px):bx + bw + px]
                lb = lab[max(0, by - py):by + bh + py, max(0, bx - px):bx + bw + px]
                oth = ((nb > 0) & (lb != j)).astype(np.uint8)
                if oth.sum() > 0:
                    # [v4.00] 옆에 있는 것이 음표 기둥(가는 세로줄)뿐이면 혼자 있는 것으로 본다(성가 78번 11마디)
                    wide_ = cv2.morphologyEx(oth, cv2.MORPH_OPEN, np.ones((1, max(2, int(0.22 * il))), np.uint8))
                    if wide_.sum() > 0:
                        continue
                ink = (lab[by:by + bh, bx:bx + bw] == j)
                sc = brush.match_templates(ink, il).get("breath", 0.0)
                if _dbg is not None:
                    _dbg.append((sid, bx, ya + by, bw, bh, round(float(sc), 2)))
                if sc < need_:
                    continue
                tcx, tcy = bx + bw / 2.0, ya + by + bh / 2.0
                left = [t for t in notes if 0 < tcx - t[1] <= 40.0 * il]      # 온음표 마디 끝의 숨표는 멀다(성가 17번: 13.5칸)
                if not left:
                    continue
                e, hx, hy = max(left, key=lambda t: t[1])
                if any(a_.get("kind") == "breath" for a_ in (e.articulations or [])):
                    continue
                e.articulations = list(e.articulations or []) + [
                    {"kind": "breath", "above": True, "dx": tcx - hx, "dy": tcy - hy}]
                done += 1
    return [f"원본의 숨표(,) {done}개를 찾아 넣었습니다"] if done else []


def _blob_flag_strokes(gray, box, stem, il):
    """[v4.00] 읽히지 않은 머리(상자만 앎)의 꼬리 줄 수. 기둥을 머리에서 따라 올라가(내려가) 끝을 찾고,
    그 끝에서 머리 쪽 2.3칸의 기둥 오른쪽에서 굵은 잉크 토막을 센다. 기둥을 못 찾으면 None.
    기둥이 위의 글자(코드 이름)에 닿아 길게 이어지면 표준 길이 3.5칸에서 끊는다(성가 71번: 'Fm' 아래 4분음표)."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = box
    up = stem == "up"
    sx = (x1 - 0.06 * il) if up else (x0 + 0.06 * il)
    ca, cb = int(max(0, sx - 0.14 * il)), int(min(W, sx + 0.14 * il + 1))
    y = int((y0 + y1) / 2.0)
    step = -1 if up else 1
    n, gap = 0, 0
    while 0 < y < H - 1 and n < 4.4 * il:
        if (gray[y, ca:cb] < 140).any():
            gap = 0
        else:
            gap += 1
            if gap > 2:
                break
        y += step
        n += 1
    length = n - gap
    if length < 2.0 * il:
        return None
    if length > 3.9 * il:
        length = 3.5 * il
    ty = (y0 + y1) / 2.0 + step * length
    ya, yb = (int(ty - 0.1 * il), int(ty + 2.3 * il)) if up else (int(ty - 2.3 * il), int(ty + 0.1 * il))
    ya, yb = max(0, ya), min(H, yb)
    cnts = []
    for fx in (0.35, 0.5, 0.65):
        x = int(sx + fx * il)
        if not (0 <= x < W - 1) or yb - ya < 3:
            continue
        col = (gray[ya:yb, x:x + 2] < 140).any(axis=1)
        runs, k = 0, 0
        for v in list(col) + [False]:
            if v:
                k += 1
            else:
                if k >= 0.18 * il:
                    runs += 1
                k = 0
        cnts.append(runs)
    return sorted(cnts)[len(cnts) // 2] if cnts else None


def _beam_at_stem(gray, e, il):
    """[v4.20] 기둥 끝에 빔이 붙어 있는가: 기둥 끝에서 왼쪽·오른쪽으로 0.25~1.0칸 구간에, 굵기 0.25칸 이상인
    잉크 띠가 (기울기 여유 0.35칸으로) 끝에서 끝까지 이어져 있으면 빔. 꼬리는 바깥 끝까지 닿지 않는다."""
    st_ = getattr(e, "src_stem", None)
    if not st_ or not e.src_bbox:
        return False
    H, W = gray.shape[:2]
    sx, sy0, sy1 = st_
    up = (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (sy0 + sy1) / 2.0
    ty = sy0 if up else sy1
    ya, yb = (int(ty - 0.5 * il), int(ty + 1.0 * il)) if up else (int(ty - 1.0 * il), int(ty + 0.5 * il))
    ya, yb = max(0, ya), min(H, yb)
    if yb - ya < 3:
        return 0
    pad = max(1, int(0.35 * il))
    best = 0
    for side in (-1, 1):
        x_near, x_far = int(sx + side * 0.25 * il), int(sx + side * 1.0 * il)
        if not (2 <= min(x_near, x_far) and max(x_near, x_far) < W - 2):
            continue

        def thick_rows(x):
            col = (gray[ya:yb, x - 1:x + 2] < 140).any(axis=1)
            out = np.zeros(len(col), bool)
            n = 0
            for i, v in enumerate(list(col) + [False]):
                if v:
                    n += 1
                else:
                    if 0.25 * il <= n <= 0.8 * il:
                        out[i - n:i] = True
                    n = 0
            return out
        far, near, mid = thick_rows(x_far), thick_rows(x_near), thick_rows(int((x_near + x_far) / 2))
        if not far.any() or not near.any() or not mid.any():
            continue
        near_d = np.convolve(near.astype(np.uint8), np.ones(2 * pad + 1, np.uint8), mode="same") > 0
        mid_d = np.convolve(mid.astype(np.uint8), np.ones(2 * pad + 1, np.uint8), mode="same") > 0
        ok_rows = far & near_d & mid_d
        # 줄 수: 바깥 끝 세로줄의 굵은 토막 가운데 기둥까지 이어진 것의 개수(1 = 8분 빔, 2 = 16분 빔)
        lv, prev, hit = 0, False, False
        for i, v in enumerate(list(far) + [False]):
            if v:
                hit = hit or bool(ok_rows[i])
            else:
                if prev and hit:
                    lv += 1
                hit = False
            prev = v
        best = max(best, lv)
    return best


def _flag_base(gray, e, il):
    """[v7.13] 꼬리 수로 본 길이: 0 → 4분, 1 → 8분, 2 → 16분, 3 → 32분(None: 모름). 꼬리 셋은 2.3칸 창에 다 들지 않아
    (기둥도 길어짐) 꼬리가 둘 이상 보이면 3.3칸 창(머리 0.3칸 앞까지)으로 한 번 더 센다(천재교육 Reality·여자의 마음: 32분음표를 4분으로)."""
    fl = _flag_strokes(gray, e, il)
    if fl >= 2 and _flag_strokes(gray, e, il, reach=3.3) >= 3:
        return 32
    return {0: 4, 1: 8, 2: 16}.get(fl)


def _flag_strokes(gray, e, il, reach=2.3):
    """[v4.00] 꼬리 줄 수(빔 없는 음표): 기둥 끝에서 머리 쪽으로 2.3칸, 기둥 오른쪽 세 군데 세로줄의 잉크 토막 수(가운데 값).
    잉크 비율로는 기둥 아래 16분(0.31)과 기둥 위 8분(0.29)이 갈리지 않는다(성가 480번)."""
    st_ = getattr(e, "src_stem", None)
    if not st_ or not e.src_bbox:
        return 0
    H, W = gray.shape[:2]
    sx, sy0, sy1 = st_
    up = (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (sy0 + sy1) / 2.0
    ty = sy0 if up else sy1
    ya, yb = (int(ty - 0.2 * il), int(ty + reach * il)) if up else (int(ty - reach * il), int(ty + 0.2 * il))
    if reach > 2.3:                                   # 넓힌 창도 머리에는 닿지 않게(머리 가장자리 0.3칸 앞까지)
        hy0, hy1 = e.src_bbox[1], e.src_bbox[1] + e.src_bbox[3]
        if up:
            yb = min(yb, int(hy0 - 0.3 * il))
        else:
            ya = max(ya, int(hy1 + 0.3 * il))
    ya, yb = max(0, ya), min(H, yb)
    cnts = []
    for fx in (0.3, 0.45, 0.6):
        x = int(sx + fx * il)
        if not (0 <= x < W - 1) or yb - ya < 3:
            continue
        col = (gray[ya:yb, x:x + 2] < 140).any(axis=1)
        runs, n = 0, 0
        for v in list(col) + [False]:
            if v:
                n += 1
            else:
                if n >= 0.18 * il:          # 오선(얇음)은 빼고
                    runs += 1
                n = 0
        cnts.append(runs)
    return sorted(cnts)[len(cnts) // 2] if cnts else 0


_REST_GLYPH = {4: "\uE4E5", 8: "\uE4E6", 16: "\uE4E7", 32: "\uE4E8"}   # [v7.13] 32분쉼표


def recover_whole_notes(score, gray, staff_groups, staff_clefs=None, _dbg=None):
    """[v4.00] 마디 안의 넓은 빈 자리(6칸 이상)에 온음표가 그려져 있으면 넣는다 — 시편 낭송음.
    (성가 465번 끝 줄: 붙임줄로 이은 온음표 둘을 Audiveris가 내보내지 않아 낭송 부분이 통째로 빠짐)
    빈 자리의 잉크에서 오선을 걷고 글꼴 온음표 머리와 맞춰(상관 0.62 이상) 찾는다. 넣은 마디가 4박 이하
    박자에서 넘치면 낭송 마디(free_meter)로 표시한다."""
    from . import brush
    from score import editing as ed
    from score.model import Element, _alter_map
    H, W = gray.shape[:2]
    done = 0
    by_sys = {}
    for m in score.measures:
        by_sys.setdefault(m.system, []).append(m)
    for sid, ms in by_sys.items():
        grp = (staff_groups or {}).get(sid)
        if not grp:
            continue
        ms = sorted(ms, key=lambda q: q.number)
        if len(grp) != 1:                      # 한 줄짜리 노래 악보에서만(피아노·합창 악보는 건드리지 않는다)
            continue
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            els = sorted(((e, m) for m in ms for e in m.elements if e.staff_no == sn and e.src_bbox and not e.is_grace),
                         key=lambda t: t[0].src_bbox[0])
            if not els:
                continue
            if len({e.voice_no for e, _m in els}) != 1:
                continue
            tmpl = brush._template("\uE0A2", 4 * il)
            if tmpl is None:
                continue
            tmpl = tmpl.astype(np.uint8)
            # 빈 자리: 줄 처음(음자리표·조표 뒤) ~ 첫 요소, 요소 사이
            row = (gray[int(ys[2]) - 1:int(ys[2]) + 2] < 140).any(axis=0)
            xs_line = np.nonzero(row)[0]
            left = (int(xs_line.min()) if len(xs_line) else 0) + 4.0 * il
            edges = [left] + [v for e, _m in els for v in (e.src_bbox[0] - 0.6 * il, e.src_bbox[0] + e.src_bbox[2] + 0.6 * il)]
            spans = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)]
            # [v9.44] 줄의 마지막 음 뒤(성가 518번 10마디 끝 낭송음)
            _bd = getattr(ms[-1], "_src_bounds", None)
            _r = _bd[1] if _bd and _bd[1] < 1e8 else (int(xs_line.max()) if len(xs_line) else 0)
            if len(edges) % 2 == 1 and _r - edges[-1] >= 6.0 * il:
                spans.append((edges[-1], _r - 0.3 * il))
            for xa_f, xb_f in spans:
                if xb_f - xa_f < 6.0 * il:
                    continue
                xa, xb = int(max(0, xa_f)), int(min(W, xb_f))
                ya, yb = int(max(0, ys[0] - 2.2 * il)), int(min(H, ys[4] + 2.2 * il))
                reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(2.2 * il)), 1))
                wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, hk)
                vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(2, int(0.28 * il))))
                thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, vk)
                clean = (reg & ~(wide & ~thick & 1)).astype(np.float32)
                if clean.shape[0] <= tmpl.shape[0] or clean.shape[1] <= tmpl.shape[1]:
                    continue
                res = cv2.matchTemplate(clean, tmpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
                found = []
                while True:
                    _mn, mx, _l, loc = cv2.minMaxLoc(res)
                    if mx < 0.62:
                        break
                    found.append((loc[0], loc[1], mx))
                    th_ = int(0.75 * tmpl.shape[0]) if xa_f == edges[-1] else tmpl.shape[0]
                    x0_, y0_ = max(0, loc[0] - tmpl.shape[1]), max(0, loc[1] - th_)
                    res[y0_:loc[1] + th_, x0_:loc[0] + tmpl.shape[1]] = -1
                    if len(found) > 4:
                        break
                # 줄 끝 빈 자리의 온음표 화음(성가 504-1번 4마디)은 화음으로 넣는 다른 단계에 맡긴다
                if xa_f == edges[-1] and any(abs(p_[0] - q_[0]) < 0.8 * il and p_ is not q_ for p_ in found for q_ in found):
                    continue
                if _dbg is not None:
                    _dbg.append((sid, sn, xa, xb, [(f[0] + xa, f[1] + ya, round(float(f[2]), 2)) for f in found]))
                for fx, fy, _sc in sorted(found):
                    gx, gy = xa + fx, ya + fy
                    cx, cy = gx + tmpl.shape[1] / 2.0, gy + tmpl.shape[0] / 2.0
                    # 온음표는 오선의 줄·칸에 정확히 놓인다(반 칸 단위에서 0.2칸 이내)
                    pos = (cy - ys[0]) / (il / 2.0)
                    if abs(pos - round(pos)) > 0.4:
                        continue
                    # 어느 마디인가: 오른쪽으로 가장 가까운 요소의 마디(없으면 왼쪽)
                    right = [(e.src_bbox[0], m) for e, m in els if e.src_bbox[0] >= cx]
                    m = min(right)[1] if right else els[-1][1]
                    # [v9.44] 원본 마디선을 알면 그 사이의 마디(성가 110번: 빈 5마디의 온음표를 6마디에 넣었다)
                    m = next((q for q in ms if getattr(q, "_src_bounds", None)
                              and q._src_bounds[0] <= cx < q._src_bounds[1]), m)
                    clef = ((staff_clefs or {}).get(sid) or ["G"] * sn)[sn - 1] if staff_clefs else "G"
                    for mm in ms:
                        if mm.number > m.number:
                            continue
                        for e in sorted(mm.elements, key=lambda e: e.src_x):
                            if e.staff_no == sn and e.clef_change and (mm.number < m.number or e.src_x <= cx):
                                clef = e.clef_change
                    dia = _DIA_TOP.get(clef, 38) - int(round(pos))
                    step, octave = _STEP[dia % 7], dia // 7
                    el = Element(kind="note", duration_base=1, dotted=False, step=step, octave=octave,
                                 alter=_alter_map(score.key_at(m.number)).get(step, 0),
                                 src_bbox=(int(gx), int(gy), int(tmpl.shape[1]), int(tmpl.shape[0])), src_x=int(gx),
                                 staff_no=sn, voice_no=els[0][0].voice_no, synthetic=True)
                    el.auto_added = True
                    m.elements.append(el)
                    done += 1
                    if not getattr(m, "free_meter", False) and getattr(score, "time_sig_known", True) \
                            and ed._capacity_of(score, m) <= 4.01 and ed.validate(score).get(m.number, ("ok",))[0] == "over":
                        m.free_meter = True
    return [f"넓은 빈 자리에 그려진 온음표(낭송음) {done}개를 넣었습니다"] if done else []


def _part_of_tall_glyph(gray, box, il, notes):
    """[v4.50] 호 후보(box=(x,y,w,h))의 잉크가 그보다 훨씬 키 큰 덩어리(글자 획)에 이어져 있는가.
    가사가 그림으로 된 악보(글자 층 없음)에서 한글의 가로획 둘(ㅏ·ㄷ)을 휜 선 하나로 읽은 경우를 거른다.
    두 음표의 기둥에 닿은 것은 괜찮다(기둥을 스치는 진짜 이음줄)."""
    try:
        import cv2
        import numpy as np
        x, y, w, h = [int(round(v)) for v in box]
        H, W = gray.shape[:2]
        pad = int(1.6 * il)
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        bw = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
        # 오선을 먼저 지운다 — 오선에 닿은 붙임줄이 오선과 한 덩어리가 되어 '키 큰 덩어리'로 보이지 않게
        lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(il * 2)), 1)))
        bw = bw & (1 - lines)
        n, lab, st, _c = _ccs(bw, 8)
        inner = lab[y - y0:y - y0 + h, x - x0:x - x0 + w]
        stem_xs = [e.src_stem[0] for e in notes if getattr(e, "src_stem", None)]
        for k in set(np.unique(inner)) - {0}:
            cx_, cy_, cw_, ch_ = st[k][:4]
            if ch_ <= h + 0.4 * il:
                continue
            # 키 큰 부분이 음표 기둥이면 괜찮다
            col = (lab == k).sum(axis=0)
            tall_cols = np.nonzero(col > 0.9 * il)[0] + x0
            if len(tall_cols) and all(any(abs(tc - sx) < 0.35 * il for sx in stem_xs) for tc in tall_cols):
                continue
            # 마디선에 닿은 붙임줄(마디선을 넘는 붙임줄 — 성가 74·445번): 키 큰 부분이 오선 높이만 한 가는 세로줄
            if ch_ >= 3.0 * il and len(tall_cols) and (tall_cols.max() - tall_cols.min()) <= 0.4 * il:
                continue
            return True
    except Exception:
        return False
    return False


def recover_arcs(score, gray, staff_groups, _dbg=None):
    """[v4.00] 이웃한 두 음표 사이에 그려진 붙임줄·이음줄을 원본에서 찾아 넣는다(Audiveris가 놓친 것).
    (성가 445·451·465·74번: 세로줄을 넘는 붙임줄 — 전곡 검증에서 '가로줄' 차이의 대부분)
    두 머리 사이 띠에서 오선을 (위아래가 빈 곳만) 지우고, 얇고 길며 가운데가 휜 덩어리 하나가
    두 머리 가까이에서 시작·끝나면 호로 본다. 같은 음이면 붙임줄, 다르면 이음줄. 같은 줄의 바로 이웃한 음표만."""
    from score.model import Arc
    H, W = gray.shape[:2]
    n_tie = n_slur = 0
    by_sys = {}
    for m in score.measures:
        by_sys.setdefault(m.system, []).append(m)
    linked = {(id(a.start), id(a.stop)) for a in score.arcs}
    # 기존 호(이음줄)가 지나가는 음표들: 시작~끝 사이(같은 보표, 시간 순)
    order = {}
    for m in sorted(score.measures, key=lambda q: q.number):
        for e in sorted(m.elements, key=lambda e: e.src_x or 0):
            order[id(e)] = (m.number, e.src_x or 0, e.staff_no)
    arc_spans = []                       # [(지나가는 음표 id 집합, 위쪽인가(모르면 None))]
    for a_ in score.arcs:
        o1, o2 = order.get(id(a_.start)), order.get(id(a_.stop))
        if not o1 or not o2:
            continue
        ids_ = {k_ for k_, o in order.items()
                if o[2] == o1[2] and (o1[0], o1[1]) <= (o[0], o[1]) <= (o2[0], o2[1])}
        side_ = getattr(a_, "src_above", None)
        if side_ is None:
            side_ = getattr(a_, "above", None)
        arc_spans.append((ids_, side_))
    for sid, ms in by_sys.items():
        grp = (staff_groups or {}).get(sid)
        if not grp:
            continue
        ms = sorted(ms, key=lambda q: q.number)
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            seq = sorted(((m.number, e.src_bbox[0], e) for m in ms for e in m.elements
                          if e.staff_no == sn and e.src_bbox and not e.is_grace and e.kind in ("note", "rest")),
                         key=lambda t: (t[0], t[1]))
            if len({t[2].voice_no for t in seq}) != 1:
                continue
            if any(getattr(t[2], "chord_group", -1) not in (-1, None) for t in seq):
                continue
            pairs = [(t1[0], t1[2], t2[2]) for t1, t2 in zip(seq, seq[1:])]
            lt = max(2, int(round(0.09 * il)))                      # 오선 반 두께(+여유)
            for _n1, a, b in pairs:
                if a.kind != "note" or b.kind != "note":
                    continue
                if (id(a), id(b)) in linked or a.tie_start or b.tie_stop:
                    continue
                ax0, ay0, aw, ah = a.src_bbox
                bx0, by0, bw, bh = b.src_bbox
                acx, acy, bcx, bcy = ax0 + aw / 2.0, ay0 + ah / 2.0, bx0 + bw / 2.0, by0 + bh / 2.0
                if bcx - acx < 2.2 * il:
                    continue
                xa, xb = int(acx), int(min(W, bcx + 1))
                best = None
                for above in (False, True):
                    if above:
                        ya, yb = int(min(acy, bcy) - 2.6 * il), int(max(acy, bcy) - 0.15 * il)
                    else:
                        ya, yb = int(min(acy, bcy) + 0.15 * il), int(max(acy, bcy) + 2.6 * il)
                    ya, yb = max(0, ya), min(H, yb)
                    if yb - ya < il:
                        continue
                    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                    # 머리 자체는 지운다(양 끝 머리 반쪽)
                    reg[:, :int(aw / 2.0 + 0.1 * il)][max(0, int(ay0 - 0.1 * il) - ya):int(ay0 + ah + 0.1 * il) - ya] = 0
                    reg[:, reg.shape[1] - int(bw / 2.0 + 0.1 * il):][max(0, int(by0 - 0.1 * il) - ya):int(by0 + bh + 0.1 * il) - ya] = 0
                    # 오선·덧줄: 줄 띠에서 위아래가 모두 빈 칸만 지운다(호가 줄과 겹친 곳은 남는다)
                    lines = [y for g in grp for y in g]     # 덧줄 자리는 지우지 않는다(거기 놓인 붙임줄 가운데가 지워짐)
                    for ly in lines:
                        r0, r1 = int(round(ly)) - lt - ya, int(round(ly)) + lt - ya
                        if r1 < 0 or r0 >= reg.shape[0]:
                            continue
                        r0c, r1c = max(0, r0), min(reg.shape[0] - 1, r1)
                        up_ = reg[r0c - 1] if r0c - 1 >= 0 else np.zeros(reg.shape[1], np.uint8)
                        dn_ = reg[r1c + 1] if r1c + 1 < reg.shape[0] else np.zeros(reg.shape[1], np.uint8)
                        bsum = reg[r0c:r1c + 1].sum(axis=0)
                        nz = bsum[bsum > 0]
                        lth = int(np.percentile(nz, 25)) if len(nz) else 0     # 오선 굵기(호가 겹치지 않은 곳)
                        # 오선과 겹쳐 그만큼 굵어진 곳은 호이므로 남긴다(성가 465번: 긴 붙임줄 가운데가 맨 아랫줄 위)
                        clear = (up_ == 0) & (dn_ == 0) & (bsum <= lth + 1)
                        reg[r0c:r1c + 1, clear] = 0
                    regd = cv2.dilate(reg, np.ones((1, 5), np.uint8))          # 줄을 지나며 생긴 틈 잇기
                    n, lab, st, _c = _ccs(regd, 8)
                    span = reg.shape[1]
                    # 후보 덩어리: 하나로 이어진 것 + (오선을 비스듬히 지나며 끊긴) 얇은 조각들을 이은 것
                    thin = []
                    for j in range(1, n):
                        bx, by, bw_, bh_, _ar = (int(v) for v in st[j])
                        if bw_ < 0.8 * il or bh_ > 1.9 * il:
                            continue
                        cm = (lab[by:by + bh_, bx:bx + bw_] == j) & (reg[by:by + bh_, bx:bx + bw_] > 0)
                        cs = cm.sum(axis=0)
                        if not (cs > 0).any() or np.median(cs[cs > 0]) > 0.4 * il:
                            continue
                        thin.append((bx, by, bw_, bh_, j))
                    thin.sort()
                    groups_ = [[t] for t in thin]
                    chain = []
                    for t in thin:                                   # 왼쪽부터 틈 2.5칸 이내로 이어 붙이기
                        if chain and t[0] - (chain[-1][0] + chain[-1][2]) <= 2.5 * il \
                                and abs((t[1] + t[3] / 2.0) - (chain[-1][1] + chain[-1][3] / 2.0)) <= 0.8 * il:
                            chain.append(t)
                        else:
                            if len(chain) > 1:
                                groups_.append(chain)
                            chain = [t]
                    if len(chain) > 1:
                        groups_.append(chain)
                    for gset in groups_:
                        bx = min(t[0] for t in gset)
                        by = min(t[1] for t in gset)
                        bw_ = max(t[0] + t[2] for t in gset) - bx
                        bh_ = max(t[1] + t[3] for t in gset) - by
                        if bw_ < max(1.6 * il, 0.62 * span) or not (0.14 * il <= bh_ <= 1.9 * il):
                            continue
                        if bx > aw / 2.0 + 1.3 * il or bx + bw_ < span - (bw / 2.0 + 1.3 * il):
                            continue
                        ids = [t[4] for t in gset]
                        comp = np.isin(lab[by:by + bh_, bx:bx + bw_], ids) & (reg[by:by + bh_, bx:bx + bw_] > 0)
                        colsum = comp.sum(axis=0)
                        cols = colsum > 0
                        if cols.mean() < (0.8 if len(gset) == 1 else 0.72):
                            continue
                        if np.median(colsum[cols]) > 0.4 * il:                 # 굵다(빔 등)
                            continue
                        # 한 세로줄에 잉크 토막이 하나(쐐기 < > 는 둘)
                        compc = cv2.morphologyEx(comp.astype(np.uint8), cv2.MORPH_CLOSE,
                                                 np.ones((max(3, int(0.2 * il)) | 1, 1), np.uint8)) > 0   # 오선과의 실틈 메우기
                        trans = (np.diff(np.vstack([np.zeros((1, comp.shape[1]), bool), compc]).astype(np.int8), axis=0) == 1).sum(axis=0)
                        if (trans[cols] == 1).mean() < 0.85:
                            continue
                        yy = np.arange(comp.shape[0])[:, None]
                        cy_col = (comp * yy).sum(axis=0) / np.maximum(1, colsum)
                        k = max(2, comp.shape[1] // 8)
                        idx = np.nonzero(cols)[0]
                        yl, yr = cy_col[idx[:k]].mean(), cy_col[idx[-k:]].mean()
                        mid = cy_col[idx[len(idx) // 2 - k // 2: len(idx) // 2 + k // 2 + 1]].mean()
                        sag = mid - (yl + yr) / 2.0                           # + 아래로 볼록
                        if abs(sag) < 0.12 * il:
                            continue                                           # 곧은 선(가사 연장선 등)
                        if (sag > 0) == above:                                 # 위쪽 호는 위로, 아래쪽 호는 아래로 볼록
                            continue
                        # 원본 곡선(3차 베지어: 양 끝 + 가운데를 지나는 대칭 곡선) — 원본 자리에 그대로 그리게
                        gx1, gy1 = xa + bx + float(idx[0]), ya + by + float(yl)
                        gx2, gy2 = xa + bx + float(idx[-1]), ya + by + float(yr)
                        gmid = ya + by + float(mid)
                        cyc = (gmid - 0.125 * (gy1 + gy2)) / 0.75
                        dxc = gx2 - gx1
                        curve = (gx1, gy1, gx1 + 0.25 * dxc, cyc, gx2 - 0.25 * dxc, cyc, gx2, gy2)
                        cand = (bw_, above, (xa + bx, ya + by, bw_, bh_), round(float(sag / il), 2), curve)
                        if best is None or cand[0] > best[0]:
                            best = cand
                if _dbg is not None:
                    _dbg.append((_n1, a.step, b.step, best))
                if best is None:
                    continue
                # [v4.11→v4.13] 두 음표를 모두 덮는 기존 호가 같은 쪽(위·아래)에 있으면 그 호의 일부다 — 넣지 않는다
                # (Audiveris가 읽은 긴 이음줄의 첫 구간을 한 겹 더 넣던 것: 성가 37·180번).
                # v4.11은 '호가 걸친 음표는 모두 건너뜀'이라 진짜 붙임줄 셋(166·292·422번)까지 놓쳤다 —
                # 반대쪽에 있는 호(이음줄 아래의 붙임줄 등)는 따로 그려진 것이므로 넣는다.
                if any(id(a) in ids_ and id(b) in ids_ and (sd_ is None or bool(sd_) == bool(best[1]))
                       for ids_, sd_ in arc_spans):
                    continue
                if _part_of_tall_glyph(gray, best[2], il, [a, b]):
                    continue                     # [v4.50] 글자(가사) 획의 일부 — 이어도 사나 7마디 '바다'의 가로획
                same = (a.step == b.step and a.octave == b.octave and a.alter == b.alter)
                arc = Arc(start=a, stop=b, kind="tie" if same else "slur", above=best[1])
                arc.src_above = best[1]
                arc.src_curve = best[4]
                arc.auto_added = True
                if same:
                    a.tie_start = True
                    b.tie_stop = True
                    n_tie += 1
                else:
                    a.slur_start = True
                    b.slur_stop = True
                    n_slur += 1
                score.arcs.append(arc)
                linked.add((id(a), id(b)))
    out = []
    if n_tie or n_slur:
        out.append("원본에 그려져 있는데 읽히지 않은 "
                   + " · ".join(x for x in (f"붙임줄 {n_tie}개" if n_tie else "", f"이음줄 {n_slur}개" if n_slur else "") if x)
                   + "를 넣었습니다")
    return out


def _scan_arc(gray, grp, il, xa, xb, ya, yb, above, erase, left_max, right_min, min_w):
    """[v8.30] 영역 [xa,xb)×[ya,yb)에서 호(붙임줄·이음줄) 잉크를 찾는다 — recover_arcs와 같은 판정(얇고, 한 세로줄에
    한 토막, 가운데가 휜 덩어리)을 쓰되 끝 조건을 넘겨받는다: 왼쪽 끝 x ≤ left_max, 오른쪽 끝 x ≥ right_min(영역 기준).
    erase: 지울 상자들(음 머리 등, 원본 좌표). 반환 (폭, 위쪽인가, 원본 상자, 휨/칸, 원본 곡선) 또는 None."""
    H, W = gray.shape[:2]
    xa, xb, ya, yb = int(max(0, xa)), int(min(W, xb)), int(max(0, ya)), int(min(H, yb))
    if xb - xa < 0.8 * il or yb - ya < il:
        return None
    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    for (ex, ey, ew, eh) in erase:
        x0_, x1_ = int(ex - 0.1 * il) - xa, int(ex + ew + 0.1 * il) - xa
        y0_, y1_ = int(ey - 0.1 * il) - ya, int(ey + eh + 0.1 * il) - ya
        if x1_ <= 0 or y1_ <= 0 or x0_ >= reg.shape[1] or y0_ >= reg.shape[0]:
            continue
        reg[max(0, y0_):max(0, y1_), max(0, x0_):max(0, x1_)] = 0
    lt = max(2, int(round(0.09 * il)))
    for ly in [y for g in grp for y in g]:
        r0, r1 = int(round(ly)) - lt - ya, int(round(ly)) + lt - ya
        if r1 < 0 or r0 >= reg.shape[0]:
            continue
        r0c, r1c = max(0, r0), min(reg.shape[0] - 1, r1)
        up_ = reg[r0c - 1] if r0c - 1 >= 0 else np.zeros(reg.shape[1], np.uint8)
        dn_ = reg[r1c + 1] if r1c + 1 < reg.shape[0] else np.zeros(reg.shape[1], np.uint8)
        bsum = reg[r0c:r1c + 1].sum(axis=0)
        nz = bsum[bsum > 0]
        lth = int(np.percentile(nz, 25)) if len(nz) else 0
        clear = (up_ == 0) & (dn_ == 0) & (bsum <= lth + 1)
        reg[r0c:r1c + 1, clear] = 0
    regd = cv2.dilate(reg, np.ones((1, 5), np.uint8))
    n, lab, st, _c = _ccs(regd, 8)
    span = reg.shape[1]
    thin = []
    for j in range(1, n):
        bx, by, bw_, bh_, _ar = (int(v) for v in st[j])
        if bw_ < 0.6 * il or bh_ > 1.9 * il:
            continue
        cm = (lab[by:by + bh_, bx:bx + bw_] == j) & (reg[by:by + bh_, bx:bx + bw_] > 0)
        cs = cm.sum(axis=0)
        if not (cs > 0).any() or np.median(cs[cs > 0]) > 0.4 * il:
            continue
        thin.append((bx, by, bw_, bh_, j))
    thin.sort()
    groups_ = [[t] for t in thin]
    chain = []
    for t in thin:
        if chain and t[0] - (chain[-1][0] + chain[-1][2]) <= 2.5 * il \
                and abs((t[1] + t[3] / 2.0) - (chain[-1][1] + chain[-1][3] / 2.0)) <= 0.8 * il:
            chain.append(t)
        else:
            if len(chain) > 1:
                groups_.append(chain)
            chain = [t]
    if len(chain) > 1:
        groups_.append(chain)
    best = None
    for gset in groups_:
        bx = min(t[0] for t in gset)
        by = min(t[1] for t in gset)
        bw_ = max(t[0] + t[2] for t in gset) - bx
        bh_ = max(t[1] + t[3] for t in gset) - by
        if bw_ < min_w or not (0.12 * il <= bh_ <= 1.9 * il):
            continue
        if bx > left_max or bx + bw_ < right_min:
            continue
        ids = [t[4] for t in gset]
        comp = np.isin(lab[by:by + bh_, bx:bx + bw_], ids) & (reg[by:by + bh_, bx:bx + bw_] > 0)
        colsum = comp.sum(axis=0)
        cols = colsum > 0
        if cols.mean() < (0.8 if len(gset) == 1 else 0.72):
            continue
        if np.median(colsum[cols]) > 0.4 * il:
            continue
        compc = cv2.morphologyEx(comp.astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((max(3, int(0.2 * il)) | 1, 1), np.uint8)) > 0
        trans = (np.diff(np.vstack([np.zeros((1, comp.shape[1]), bool), compc]).astype(np.int8), axis=0) == 1).sum(axis=0)
        if (trans[cols] == 1).mean() < 0.85:
            continue
        yy = np.arange(comp.shape[0])[:, None]
        cy_col = (comp * yy).sum(axis=0) / np.maximum(1, colsum)
        k = max(2, comp.shape[1] // 8)
        idx = np.nonzero(cols)[0]
        yl, yr = cy_col[idx[:k]].mean(), cy_col[idx[-k:]].mean()
        mid = cy_col[idx[len(idx) // 2 - k // 2: len(idx) // 2 + k // 2 + 1]].mean()
        sag = mid - (yl + yr) / 2.0
        # 반쪽 호(줄 끝·줄 머리)는 한쪽으로만 내려가거나 올라가므로 휨 대신 '양 끝 높이 차 + 휨'을 본다
        bend = abs(sag) if (right_min < span - 1.5 * il and left_max > 1.5 * il) else max(abs(sag), 0.5 * abs(yr - yl))
        if bend < 0.12 * il:
            continue
        if right_min < span - 1.5 * il and left_max > 1.5 * il:
            if (sag > 0) == above:
                continue
        else:
            # 반쪽 호: 머리 쪽 끝이 바깥쪽(위 호는 아래, 아래 호는 위)에 있어야 한다
            head_end_y = yl if left_max <= 1.5 * il else yr
            far_end_y = yr if left_max <= 1.5 * il else yl
            if sag != 0 and (sag > 0) == above and abs(sag) > 0.2 * il:
                continue
            if above and head_end_y < far_end_y - 0.1 * il:
                continue
            if not above and head_end_y > far_end_y + 0.1 * il:
                continue
        gx1, gy1 = xa + bx + float(idx[0]), ya + by + float(yl)
        gx2, gy2 = xa + bx + float(idx[-1]), ya + by + float(yr)
        gmid = ya + by + float(mid)
        cyc = (gmid - 0.125 * (gy1 + gy2)) / 0.75
        dxc = gx2 - gx1
        curve = (gx1, gy1, gx1 + 0.25 * dxc, cyc, gx2 - 0.25 * dxc, cyc, gx2, gy2)
        cand = (bw_, above, (xa + bx, ya + by, bw_, bh_), round(float(sag / il), 2), curve)
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def recover_arcs_more(score, gray, staff_groups):
    """[v8.30] recover_arcs가 보지 않던 붙임줄·이음줄을 원본에서 찾아 넣는다 — 실습실 전곡 검증의 '이음줄·붙임줄'(86)·
    '모르는 기호'(143) 대부분이 이 셋이었다:
      ① 화음·여러 성부 보표의 이웃한 두 음(recover_arcs는 한 성부·화음 없는 보표만 봤다) — 하얀 겨울로 간다 36·37,
         Over the Rainbow 화음 이음줄 등
      ② 가까운 두 음(머리 사이 1.0~2.2칸) — 꾸밈음→음, 8분 두 음의 짧은 이음줄. 기둥 쪽(꼬리·빔이 있는 쪽)은 보지 않는다
      ③ 줄 끝에서 다음 줄로 넘어가는 붙임줄·이음줄(줄 끝 반쪽 / 다음 줄 머리 반쪽) — 0951 17마디, 첫눈 25마디 등
    같은 음이 있으면 붙임줄(화음은 가장 가까운 한 가닥 — 나머지는 complete_chord_ties가 채운다), 없으면 이음줄.
    반환: 알림 문구 목록."""
    from score.model import Arc
    if gray is None:
        return []
    H, W = gray.shape[:2]
    linked = {(id(a.start), id(a.stop)) for a in score.arcs}
    order, ms_all = {}, sorted(score.measures, key=lambda q: q.number)
    for m in ms_all:
        for e in sorted(m.elements, key=lambda e: e.src_x or 0):
            order[id(e)] = (m.number, e.src_x or 0, e.staff_no)
    arc_spans = []
    for a_ in score.arcs:
        o1, o2 = order.get(id(a_.start)), order.get(id(a_.stop))
        if not o1 or not o2:
            continue
        ids_ = {k_ for k_, o in order.items()
                if o[2] == o1[2] and (o1[0], o1[1]) <= (o[0], o[1]) <= (o2[0], o2[1])}
        sd = getattr(a_, "src_above", None)
        arc_spans.append((ids_, getattr(a_, "above", None) if sd is None else sd))
    by_sys = {}
    for m in ms_all:
        by_sys.setdefault(m.system, []).append(m)
    systems = sorted(by_sys)
    sys_of = {id(e): m.system for m in ms_all for e in m.elements}
    # 이미 있는 호가 덮는 가로 구간(같은 줄·보표) — 화음 음 객체가 달라도 같은 자리면 또 넣지 않는다
    spans_x = []
    for a_ in score.arcs:
        if not (a_.start.src_bbox and a_.stop.src_bbox):
            continue
        if sys_of.get(id(a_.start)) != sys_of.get(id(a_.stop)):
            continue
        sd = getattr(a_, "src_above", None)
        spans_x.append((sys_of.get(id(a_.start)), a_.start.staff_no,
                        a_.start.src_bbox[0] + a_.start.src_bbox[2] / 2.0,
                        a_.stop.src_bbox[0] + a_.stop.src_bbox[2] / 2.0,
                        getattr(a_, "above", None) if sd is None else sd))

    def same_pitch(p, q):
        return p.step == q.step and p.octave == q.octave and (p.alter or 0) == (q.alter or 0)

    def stem_side(e):
        st_ = getattr(e, "src_stem", None)
        if not st_ or not e.src_bbox:
            return None
        return "up" if (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (st_[1] + st_[2]) / 2.0 else "down"

    def slots_of(ms, sn, v):
        sl = {}
        for m in ms:
            for e in m.elements:
                if e.kind != "note" or e.is_grace or e.staff_no != sn or e.voice_no != v or not e.src_bbox:
                    continue
                k = (m.number, e.chord_group) if e.chord_group not in (-1, None) else (m.number, id(e))
                sl.setdefault(k, []).append(e)
        return sorted(sl.values(), key=lambda g: (order[id(g[0])][0], min(q.src_bbox[0] for q in g)))

    def add_arc(a, b, best, half=None):
        if (id(a), id(b)) in linked:
            return 0
        same = same_pitch(a, b)
        arc = Arc(start=a, stop=b, kind="tie" if same else "slur", above=best[1])
        arc.src_above = best[1]
        if half is None:
            arc.src_curve = best[4]
        else:
            if half[0] is not None:
                arc.src_curve_a = half[0]
            if half[1] is not None:
                arc.src_curve_b = half[1]
        arc.auto_added = True
        if same:
            a.tie_start = True
            b.tie_stop = True
        else:
            a.slur_start = True
            b.slur_stop = True
        score.arcs.append(arc)
        linked.add((id(a), id(b)))
        return 1

    n_in, n_cross = 0, 0
    for si, sid in enumerate(systems):
        grp = (staff_groups or {}).get(sid)
        if not grp:
            continue
        ms = by_sys[sid]
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            if il <= 2:
                continue
            notes_sn = [e for m in ms for e in m.elements if e.staff_no == sn and e.kind in ("note", "rest") and e.src_bbox]
            voices = sorted({e.voice_no for e in notes_sn if e.kind == "note"})
            simple = len({e.voice_no for e in notes_sn}) == 1 and not any(
                getattr(e, "chord_group", -1) not in (-1, None) for e in notes_sn)
            for v in voices:
                seq = slots_of(ms, sn, v)
                # ── ①② 이웃한 두 자리 ──
                for sa, sb in zip(seq, seq[1:]):
                    acx = sum(q.src_bbox[0] + q.src_bbox[2] / 2.0 for q in sa) / len(sa)
                    bcx = sum(q.src_bbox[0] + q.src_bbox[2] / 2.0 for q in sb) / len(sb)
                    dx = bcx - acx
                    if dx < 1.0 * il:
                        continue
                    if simple and dx >= 2.2 * il:
                        continue                       # recover_arcs가 이미 본 경우
                    # 사이에 다른 성부·쉼표가 끼어 있으면(같은 보표) 이웃이 아니다
                    if any(r.kind == "rest" and r.voice_no == v and acx < r.src_bbox[0] + r.src_bbox[2] / 2.0 < bcx
                           for r in notes_sn):
                        continue
                    if any(q.tie_start or q.slur_start for q in sa) or any(q.tie_stop or q.slur_stop for q in sb):
                        continue                       # 이미 호가 걸린 화음(빠진 가닥은 complete_chord_ties가)
                    if any((id(p), id(q)) in linked for p in sa for q in sb):
                        continue
                    erase = [tuple(q.src_bbox) for q in sa + sb]
                    short = dx < 2.2 * il
                    found = None
                    chord_both = (len(sa) > 1 or len(sb) > 1) and \
                        len([1 for p in sa for q in sb if same_pitch(p, q)]) > 1
                    founds = []
                    for above in (False, True):
                        ra = min(sa, key=lambda q: q.src_bbox[1]) if above else max(sa, key=lambda q: q.src_bbox[1])
                        rb = min(sb, key=lambda q: q.src_bbox[1]) if above else max(sb, key=lambda q: q.src_bbox[1])
                        sides = {stem_side(ra), stem_side(rb)}
                        if short and (("up" in sides and above) or ("down" in sides and not above)):
                            continue                   # 기둥 쪽(꼬리·빔)
                        if short and None in sides and len(sides) == 1:
                            pass
                        acy = ra.src_bbox[1] + ra.src_bbox[3] / 2.0
                        bcy = rb.src_bbox[1] + rb.src_bbox[3] / 2.0
                        # [v9.01] 다른 성부 머리가 바깥쪽(호가 놓일 쪽)에 같이 서 있으면 그 호는 그 성부의 것이다
                        def _blocked(r_, cx_, cy_):
                            return any(o.kind == "note" and o.voice_no != v
                                       and abs(o.src_bbox[0] + o.src_bbox[2] / 2.0 - cx_) < 0.8 * il
                                       and ((o.src_bbox[1] + o.src_bbox[3] / 2.0 < cy_ - 0.3 * il) if above
                                            else (o.src_bbox[1] + o.src_bbox[3] / 2.0 > cy_ + 0.3 * il))
                                       for o in notes_sn)
                        if _blocked(ra, acx, acy) or _blocked(rb, bcx, bcy):
                            continue
                        if above:
                            ya_, yb_ = min(acy, bcy) - 2.6 * il, max(acy, bcy) - 0.15 * il
                        else:
                            ya_, yb_ = min(acy, bcy) + 0.15 * il, max(acy, bcy) + 2.6 * il
                        xa_, xb_ = int(acx), int(bcx + 1)
                        span = xb_ - xa_
                        aw2 = ra.src_bbox[2] / 2.0
                        bw2 = rb.src_bbox[2] / 2.0
                        best = _scan_arc(gray, grp, il, xa_, xb_, ya_, yb_, above, erase,
                                         aw2 + (0.8 if short else 1.3) * il,
                                         span - (bw2 + (0.8 if short else 1.3) * il),
                                         max(0.8 * il if short else 1.6 * il, 0.62 * span))
                        if best is None:
                            continue
                        if any(id(ra) in ids_ and id(rb) in ids_ and (sd_ is None or bool(sd_) == bool(best[1]))
                               for ids_, sd_ in arc_spans):
                            continue
                        if any(s_ == sid and st_ == sn and (sd_ is None or bool(sd_) == bool(best[1]))
                               and min(x2_, bcx) - max(x1_, acx) > 0.6 * (bcx - acx)
                               for s_, st_, x1_, x2_, sd_ in spans_x):
                            continue
                        if _part_of_tall_glyph(gray, best[2], il, [ra, rb]):
                            continue
                        founds.append((ra, rb, best))
                        if found is None or best[0] > found[2][0]:
                            found = (ra, rb, best)
                    if found is None:
                        continue
                    # [v9.01] 화음 붙임줄: 위·아래 가닥을 각각 원본 곡선 그대로(한 가닥만 넣으면 나머지를 기본 자리로 그려 어긋났다)
                    pairs = [(p, q) for p in sa for q in sb if same_pitch(p, q)]
                    for ra, rb, best in (founds if chord_both else [found]):
                        if pairs:
                            cy_arc = best[2][1] + best[2][3] / 2.0
                            ra, rb = min(pairs, key=lambda t: abs(t[0].src_bbox[1] + t[0].src_bbox[3] / 2.0 - cy_arc))
                        if ra.tie_start and same_pitch(ra, rb):
                            continue
                        n_in += add_arc(ra, rb, best)
                # ── ③ 줄 끝 → 다음 줄 ──
                if not seq or si + 1 >= len(systems):
                    continue
                last = seq[-1]
                if any(q.tie_start or q.slur_start for q in last):
                    continue
                m_last = max(ms, key=lambda q: q.number)
                bd = getattr(m_last, "_src_bounds", None)
                if not bd or bd[1] > 1e8:
                    continue
                nxt_ms = by_sys[systems[si + 1]]
                grp2 = (staff_groups or {}).get(systems[si + 1])
                if not grp2 or sn - 1 >= len(grp2):
                    continue
                seq2 = slots_of(nxt_ms, sn, v)
                if not seq2:
                    continue
                first = seq2[0]
                if any(q.tie_stop or q.slur_stop for q in first):
                    continue
                acx = sum(q.src_bbox[0] + q.src_bbox[2] / 2.0 for q in last) / len(last)
                xend = bd[1]
                if xend - acx < 1.2 * il:
                    continue
                if any(r.kind == "rest" and r.voice_no == v and r.src_bbox[0] > acx for r in notes_sn):
                    continue
                found = None
                for above in (False, True):
                    ra = min(last, key=lambda q: q.src_bbox[1]) if above else max(last, key=lambda q: q.src_bbox[1])
                    acy = ra.src_bbox[1] + ra.src_bbox[3] / 2.0
                    ya_, yb_ = (acy - 2.2 * il, acy - 0.1 * il) if above else (acy + 0.1 * il, acy + 2.2 * il)
                    xa_, xb_ = int(acx), int(xend + 0.6 * il)
                    span = xb_ - xa_
                    best = _scan_arc(gray, grp, il, xa_, xb_, ya_, yb_, above, [tuple(q.src_bbox) for q in last],
                                     ra.src_bbox[2] / 2.0 + 1.0 * il, span - 1.6 * il, max(1.0 * il, 0.55 * (span - 0.6 * il)))
                    if best is None:
                        continue
                    if found is None or best[0] > found[1][0]:
                        found = (ra, best)
                if found is None:
                    continue
                ra, best = found
                il2 = (grp2[sn - 1][4] - grp2[sn - 1][0]) / 4.0
                pairs = [q for q in first if same_pitch(ra, q)] or [q for p in last for q in first if same_pitch(p, q)]
                rb = pairs[0] if pairs else (min(first, key=lambda q: q.src_bbox[1]) if best[1] else
                                             max(first, key=lambda q: q.src_bbox[1]))
                if pairs and not same_pitch(ra, rb):
                    ra = next(p for p in last if same_pitch(p, rb))
                # 다음 줄 머리 반쪽(있으면 그 곡선도)
                m_first = min(nxt_ms, key=lambda q: q.number)
                bd2 = getattr(m_first, "_src_bounds", None)
                bcx = rb.src_bbox[0] + rb.src_bbox[2] / 2.0
                xs_ = max(0, int(bcx - 4.0 * il2))
                if bd2 and bd2[0] < 1e8:
                    xs_ = max(xs_, int(bd2[0]))
                bcy = rb.src_bbox[1] + rb.src_bbox[3] / 2.0
                ya2, yb2 = (bcy - 2.2 * il2, bcy - 0.1 * il2) if best[1] else (bcy + 0.1 * il2, bcy + 2.2 * il2)
                span2 = int(bcx) - xs_
                half_b = None
                if span2 > 1.0 * il2:
                    b2 = _scan_arc(gray, grp2, il2, xs_, int(bcx) + 1, ya2, yb2, best[1], [tuple(q.src_bbox) for q in first],
                                   1.2 * il2, span2 - (rb.src_bbox[2] / 2.0 + 1.0 * il2), 0.8 * il2)
                    if b2 is not None:
                        half_b = b2[4]
                if half_b is None:
                    continue                   # 다음 줄 머리 반쪽이 원본에 안 보이면 넣지 않는다(기본 반쪽을 그리면 원본과 달라짐)
                n_cross += add_arc(ra, rb, best, half=(best[4], half_b))
    out = []
    if n_in or n_cross:
        out.append("원본의 붙임줄·이음줄을 더 찾아 넣었습니다: "
                   + " · ".join(x for x in (f"화음·짧은 호 {n_in}개" if n_in else "",
                                            f"줄을 넘는 호 {n_cross}개" if n_cross else "") if x))
    return out


def _follow_line(ink, thinmax, x0, y0, slope0, il, max_len, gap_max, step=1):
    """[v9.00] 선 따라가기: (x0, y0)에서 오른쪽으로 한 열씩, 앞 기울기로 다음 높이를 내다보며 가장 가까운 잉크 토막을 잇는다.
    가는 토막(≤ thinmax)은 그대로 따라가고, 굵은 토막(기둥·빔·머리와 겹친 곳)은 내다본 높이로 '건너간다'.
    잉크가 없으면 gap_max 열까지 비어도 계속. 반환: (점 목록[(x, y)], 건너간 열 수)."""
    H, W = ink.shape
    pts = [(x0, float(y0))]
    y, sl = float(y0), float(slope0)
    gap, bridged, x = 0, 0, x0
    tol = max(2.0, 0.22 * il)
    while x + step < W and x - x0 < max_len:
        x += step
        yp = y + sl * step
        col = ink[:, x]
        lo, hi = int(max(0, yp - 0.6 * il)), int(min(H, yp + 0.6 * il + 1))
        seg = col[lo:hi]
        best = None
        if seg.any():
            d = np.diff(np.concatenate([[0], seg.astype(np.int8), [0]]))
            st_, en_ = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
            for a_, b_ in zip(st_, en_):
                c_ = lo + (a_ + b_ - 1) / 2.0
                # 토막이 창 끝에 걸쳐 있으면(기둥처럼 긴 것) 실제 길이는 더 길다
                long_ = (a_ == 0 or b_ == len(seg))
                L_ = b_ - a_
                dd = abs(c_ - yp)
                if dd > tol + (0.5 * L_ if L_ > thinmax else 0):
                    continue
                if best is None or dd < best[0]:
                    best = (dd, c_, L_, long_)
        if best is None:
            gap += 1
            if gap > gap_max:
                break
            y = yp
            continue
        gap = 0
        _dd, c_, L_, long_ = best
        if L_ <= thinmax and not long_:
            ny = c_
            sl = 0.75 * sl + 0.25 * (ny - y) / step
            y = ny
            pts.append((x, y))
        else:
            bridged += 1
            y = yp
            pts.append((x, y))
    # 끝의 빈 열은 버린다
    while len(pts) > 1 and pts[-1][0] > x - gap - 1 and gap > 0:
        break
    return pts, bridged


def recover_arcs_trace(score, gray, staff_groups):
    """[v9.00] 선 따라가기로 붙임줄·이음줄 찾기. 덩어리 하나를 호 하나로 보는 recover_arcs·recover_arcs_more는 호가
    기둥·빔·꼬리·글자에 닿으면 한 덩어리가 되어 놓쳤다(실습실 '이음줄'·'모르는 기호'의 가장 큰 원인). 여기서는
    ① 각 음 머리 위·아래(기둥 쪽이면 기둥 끝)에서 가는 잉크 토막을 씨앗으로 잡고 ② 오른쪽으로 한 열씩 기울기를 이어
    따라가되, 기둥·빔처럼 굵은 곳은 내다본 높이로 건너가고 ③ 끝난 곳 가까이(1.5칸) 같은 보표의 다른 음 머리가 있으면
    ④ 휜 방향이 맞고(위 호는 가운데가 위로), 건너간 열이 40% 이하이며, 매끄러운(2차 곡선에서 0.15칸 안) 경우만 호로 본다.
    여러 음을 건너는 긴 이음줄도 같은 방법으로 찾는다. [v9.01] 화음은 맨 위·맨 아래 음만 시작·끝으로 쓰고, 곡선 없는 기존 호에는 따라간 곡선만 붙인다.
    반환: 알림 문구 목록."""
    from score.model import Arc
    if gray is None:
        return []
    H, W = gray.shape[:2]
    linked = {(id(a.start), id(a.stop)) for a in score.arcs}
    started = {id(a.start) for a in score.arcs}
    stopped = {id(a.stop) for a in score.arcs}
    # [v9.01] 곡선 없이 들어온 호(Audiveris가 끝음만 알려 준 것 등)는 기본 자리에 그려져 원본과 어긋났다 —
    #         같은 방법으로 원본 곡선을 따라가 찾으면 그 곡선을 붙인다(새 호는 넣지 않는다)
    nocurve = {}
    for a_ in score.arcs:
        if getattr(a_, "src_curve", None) is None and getattr(a_, "src_curve_a", None) is None \
                and not getattr(a_, "src_poly", None) and a_.start.src_bbox and a_.stop.src_bbox:
            nocurve.setdefault(id(a_.start), a_)
    n_snap = 0
    by_sys = {}
    for m in score.measures:
        by_sys.setdefault(m.system, []).append(m)
    sys_of = {id(e): m.system for m in score.measures for e in m.elements}
    spans_x = []
    for a_ in score.arcs:
        if a_.start.src_bbox and a_.stop.src_bbox and sys_of.get(id(a_.start)) == sys_of.get(id(a_.stop)):
            sd = getattr(a_, "src_above", None)
            spans_x.append((sys_of.get(id(a_.start)), a_.start.staff_no,
                            a_.start.src_bbox[0] + a_.start.src_bbox[2] / 2.0,
                            a_.stop.src_bbox[0] + a_.stop.src_bbox[2] / 2.0,
                            getattr(a_, "above", None) if sd is None else sd))
    found = 0
    for sid, ms in by_sys.items():
        grp = (staff_groups or {}).get(sid)
        if not grp:
            continue
        ms_sorted = sorted(ms, key=lambda q: q.number)
        bd_last = getattr(ms_sorted[-1], "_src_bounds", None)
        sids = sorted(by_sys)
        nxt_first = None
        if sids.index(sid) + 1 < len(sids):
            nxt_first = {}
            for m2 in sorted(by_sys[sids[sids.index(sid) + 1]], key=lambda q: q.number):
                for e2 in sorted(m2.elements, key=lambda q: (q.src_bbox or (1e9,))[0]):
                    if e2.kind == "note" and e2.src_bbox and not e2.is_grace:
                        nxt_first.setdefault((e2.staff_no, e2.voice_no), e2)
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            if il <= 2:
                continue
            # [v9.01] 꾸밈음도 호의 시작음으로 본다(끝음은 꾸밈음이 아닌 음)
            notes = [e for m in ms for e in m.elements if e.kind == "note" and e.staff_no == sn and e.src_bbox]
            if len(notes) < 2:
                continue
            ya, yb = int(max(0, ys[0] - 4.0 * il)), int(min(H, ys[4] + 4.0 * il))
            xa = int(max(0, min(e.src_bbox[0] for e in notes) - il))
            xb = int(min(W, (bd_last[1] if bd_last and bd_last[1] < 1e8 else max(e.src_bbox[0] + e.src_bbox[2]
                                                                                     for e in notes)) + il))
            reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            # 오선 지우기(호가 지나가는 곳은 남긴다 — _scan_arc와 같은 방식)
            lt = max(2, int(round(0.09 * il)))
            for ly in [y for g in grp for y in g]:
                r0, r1 = int(round(ly)) - lt - ya, int(round(ly)) + lt - ya
                if r1 < 0 or r0 >= reg.shape[0]:
                    continue
                r0c, r1c = max(0, r0), min(reg.shape[0] - 1, r1)
                up_ = reg[r0c - 1] if r0c - 1 >= 0 else np.zeros(reg.shape[1], np.uint8)
                dn_ = reg[r1c + 1] if r1c + 1 < reg.shape[0] else np.zeros(reg.shape[1], np.uint8)
                bsum = reg[r0c:r1c + 1].sum(axis=0)
                nz = bsum[bsum > 0]
                lth = int(np.percentile(nz, 25)) if len(nz) else 0
                clear = (up_ == 0) & (dn_ == 0) & (bsum <= lth + 1)
                reg[r0c:r1c + 1, clear] = 0
            # 음 머리 지우기(호 끝이 머리에 붙어 있으면 머리를 따라 내려가지 않게)
            all_heads = [e for m in ms for e in m.elements if e.kind == "note" and e.src_bbox]
            for e in all_heads:
                x0_, y0_, w_, h_ = e.src_bbox
                reg[max(0, int(y0_ - ya - 1)):max(0, int(y0_ + h_ - ya + 1)),
                    max(0, int(x0_ - xa - 1)):max(0, int(x0_ + w_ - xa + 1))] = 0
            thinmax = max(3, int(0.42 * il))
            notes.sort(key=lambda e: e.src_bbox[0])
            taken_ends = set()
            # [v9.01] 화음은 맨 위 음(위 호)·맨 아래 음(아래 호)만 호의 끝이 된다
            cg_top, cg_bot = {}, {}
            mnum_ = {id(e): m.number for m in ms for e in m.elements}
            for e in notes:
                cg = getattr(e, "chord_group", -1)
                if cg in (-1, None):
                    continue
                k = (mnum_.get(id(e)), e.voice_no, cg)
                if k not in cg_top or e.src_bbox[1] < cg_top[k].src_bbox[1]:
                    cg_top[k] = e
                if k not in cg_bot or e.src_bbox[1] > cg_bot[k].src_bbox[1]:
                    cg_bot[k] = e

            def _end_ok(e, above):
                cg = getattr(e, "chord_group", -1)
                if cg in (-1, None):
                    return True
                k = (mnum_.get(id(e)), e.voice_no, cg)
                return (cg_top.get(k) is e) if above else (cg_bot.get(k) is e)
            for A in notes:
                snap = nocurve.get(id(A))
                if (id(A) in started and snap is None) or not (_end_ok(A, True) or _end_ok(A, False)):
                    continue
                ax0, ay0, aw, ah = A.src_bbox
                acx, acy = ax0 + aw / 2.0, ay0 + ah / 2.0
                st_ = getattr(A, "src_stem", None)
                stem_up = None
                if st_:
                    stem_up = acy > (st_[1] + st_[2]) / 2.0
                best = None
                for above in (True, False):
                    if not _end_ok(A, above):
                        continue
                    if snap is not None and getattr(snap, "src_above", None) is not None \
                            and bool(snap.src_above) != above:
                        continue
                    # 씨앗 상자: 머리 위(아래) 1.2칸, 기둥 쪽이면 기둥 끝 둘레
                    if above:
                        sy0, sy1 = (st_[1] - 1.0 * il, st_[1] + 1.8 * il) if (st_ and stem_up) else (ay0 - 1.3 * il, ay0 + 0.1 * il)
                        fy0, fy1 = sy0 - 1.4 * il, sy0          # [v9.01] 기둥 쪽은 기둥 옆(끝에서 1.8칸 안)에서 시작하는 호도 본다. 먼 씨앗: 머리·기둥 끝보다 더 위에서 시작하는 이음줄
                    else:
                        sy0, sy1 = (st_[2] - 1.8 * il, st_[2] + 1.0 * il) if (st_ and stem_up is False) else (ay0 + ah - 0.1 * il, ay0 + ah + 1.3 * il)
                        fy0, fy1 = sy1, sy1 + 1.4 * il
                    sx0, sx1 = acx - 0.2 * il, acx + aw / 2.0 + 1.2 * il
                    seeds = []
                    for xx, (by0_, by1_, cap_) in [(xx, b_) for b_ in ((sy0, sy1, 6), (fy0, fy1, 10))
                                                   for xx in range(int(sx0) - xa, int(sx1) - xa)]:
                        if not (0 <= xx < reg.shape[1]) or len(seeds) >= cap_:
                            continue
                        lo, hi = int(max(0, by0_ - ya)), int(min(reg.shape[0], by1_ - ya))
                        if hi <= lo:
                            continue
                        col = reg[lo:hi, xx]
                        if not col.any():
                            continue
                        d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
                        for a_, b_ in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                            if b_ - a_ <= thinmax and a_ > 0 and b_ < len(col):
                                yy_ = lo + (a_ + b_ - 1) / 2.0
                                if all(abs(yy_ - q[1]) > 0.3 * il or abs(xx - q[0]) > 0.6 * il for q in seeds):
                                    seeds.append((xx, yy_))
                    if not seeds:
                        continue
                    sl0 = -0.4 if above else 0.4        # 첫 기울기: 위 호는 올라가며(−), 아래 호는 내려가며(+)
                    trials = []
                    for seed in seeds:
                        pts, bridged = _follow_line(reg, thinmax, seed[0], seed[1], sl0, il,
                                                    max_len=int(min(reg.shape[1] - seed[0] - 1, 30 * il)),
                                                    gap_max=int(0.35 * il))
                        if len(pts) >= 3:
                            trials.append((pts[-1][0] - pts[0][0], pts, bridged))
                    if not trials:
                        continue
                    _w, pts, bridged = max(trials, key=lambda t: t[0])
                    xs = np.array([p[0] for p in pts], float)
                    yv = np.array([p[1] for p in pts], float)
                    span = xs[-1] - xs[0]
                    if span < 1.2 * il or bridged > 0.4 * len(pts):
                        continue
                    cf = np.polyfit(xs, yv, 2)
                    res = np.abs(np.polyval(cf, xs) - yv)
                    if np.percentile(res, 90) > 0.18 * il:
                        continue
                    mid = np.polyval(cf, (xs[0] + xs[-1]) / 2.0)
                    sag = mid - (np.polyval(cf, xs[0]) + np.polyval(cf, xs[-1])) / 2.0
                    if abs(sag) < 0.1 * il or (sag < 0) != above:
                        continue
                    if abs(sag) > 0.35 * span + 0.5 * il:
                        continue
                    ex, ey = xs[-1] + xa, yv[-1] + ya
                    # 끝 가까이의 다른 음
                    cands = []
                    for B in notes:
                        if snap is not None:
                            if B is not snap.stop:
                                continue
                        elif B is A or B.is_grace or not _end_ok(B, above) or id(B) in stopped:
                            continue
                        if getattr(B, "chord_group", -1) not in (-1, None) and \
                                getattr(B, "chord_group", -1) == getattr(A, "chord_group", -2) and \
                                sys_of.get(id(B)) is sys_of.get(id(A)) and abs(B.src_bbox[0] - A.src_bbox[0]) < il:
                            continue
                        bx0, by0, bw_, bh_ = B.src_bbox
                        bcx = bx0 + bw_ / 2.0
                        if bcx <= acx + 0.8 * il or B.voice_no != A.voice_no:
                            continue
                        if not (bcx - 1.6 * il <= ex <= bcx + 0.8 * il):
                            continue
                        stb = getattr(B, "src_stem", None)
                        ty = by0 if above else by0 + bh_
                        if stb:
                            b_up = (by0 + bh_ / 2.0) > (stb[1] + stb[2]) / 2.0
                            if above and b_up:
                                ty = stb[1]
                            if not above and not b_up:
                                ty = stb[2]
                        dy_ = (ty - ey) if above else (ey - ty)
                        hy_ = by0 if above else by0 + bh_          # [v9.01] 기둥 쪽이어도 머리 옆에서 끝나는 호
                        dh_ = (hy_ - ey) if above else (ey - hy_)
                        if -0.6 * il <= dy_ <= 1.6 * il or -0.6 * il <= dh_ <= 1.6 * il:
                            cands.append((abs(bcx - ex), B))
                    if not cands and snap is not None:
                        continue
                    if not cands:
                        # 줄 끝까지 간 호: 다음 줄 첫 음(같은 보표·성부)으로 잇는다 — 다음 줄 반쪽이 원본에 없으면 그리지 않는다
                        x_end_staff = (bd_last[1] if bd_last and bd_last[1] < 1e8 else None)
                        if x_end_staff is None or ex < x_end_staff - 1.0 * il or nxt_first is None:
                            continue
                        Bn = nxt_first.get((sn, A.voice_no))
                        if Bn is None or getattr(Bn, "chord_group", -1) not in (-1, None) or id(Bn) in stopped:
                            continue
                        cand = (span, above, Bn, xs + xa, yv + ya, cf)
                        if best is None or cand[0] > best[0]:
                            best = cand
                        continue
                    B = min(cands, key=lambda t: t[0])[1]
                    if (id(A), id(B)) in linked and snap is None:
                        continue
                    bcx = B.src_bbox[0] + B.src_bbox[2] / 2.0
                    if snap is None and any(s_ == sid and stn == sn and (sd_ is None or bool(sd_) == above)
                           and min(x2_, bcx) - max(x1_, acx) > 0.6 * (bcx - acx) for s_, stn, x1_, x2_, sd_ in spans_x):
                        continue
                    cand = (span, above, B, xs + xa, yv + ya, cf)
                    if best is None or cand[0] > best[0]:
                        best = cand
                if best is None:
                    continue
                span, above, B, gx, gy, cf = best
                # 같은 곡선을 다른 음에서 또 찾은 것(긴 이음줄 아래의 음들) — 끝점이 같으면 처음 것(왼쪽 음)만
                end_key = (sn, int(round(float(gx[-1]) / (0.5 * il))), int(round(float(gy[-1]) / (0.5 * il))))
                if end_key in taken_ends:
                    continue
                if snap is None:
                    taken_ends.add(end_key)          # 곡선만 맞춘 호는 다른 호의 끝을 막지 않는다
                if snap is not None:
                    x1g, x2g = float(gx[0]), float(gx[-1])
                    y1g, y2g = float(gy[0]), float(gy[-1])
                    ymid = float(np.polyval(cf, (gx[0] + gx[-1]) / 2.0 - xa) + ya)
                    cyc = (ymid - 0.125 * (y1g + y2g)) / 0.75
                    dxc = x2g - x1g
                    snap.src_curve = (x1g, y1g, x1g + 0.25 * dxc, cyc, x2g - 0.25 * dxc, cyc, x2g, y2g)
                    snap.src_above = above
                    snap.above = above
                    nocurve.pop(id(A), None)
                    n_snap += 1
                    continue
                cross = sys_of.get(id(B)) != sid
                same = (A.step == B.step and A.octave == B.octave and (A.alter or 0) == (B.alter or 0))
                # 붙임줄은 바로 이웃한 같은 음만
                between = [] if cross else [e for e in notes if A.src_bbox[0] < e.src_bbox[0] < B.src_bbox[0]
                                            and e.voice_no == A.voice_no]
                kind = "tie" if (same and not between) else "slur"
                if kind == "tie" and A.tie_start:
                    continue
                x1g, x2g = float(gx[0]), float(gx[-1])
                y1g, y2g = float(gy[0]), float(gy[-1])
                ymid = float(np.polyval(cf, (gx[0] + gx[-1]) / 2.0 - xa) + ya)
                cyc = (ymid - 0.125 * (y1g + y2g)) / 0.75
                dxc = x2g - x1g
                arc = Arc(start=A, stop=B, kind=kind, above=above)
                arc.src_above = above
                if cross:
                    arc.src_curve_a = (x1g, y1g, x1g + 0.25 * dxc, cyc, x2g - 0.25 * dxc, cyc, x2g, y2g)
                    # 다음 줄 머리 반쪽: 원본에 있으면 그 곡선, 없으면 그리지 않는다
                    sid2 = sys_of.get(id(B))
                    grp2 = (staff_groups or {}).get(sid2) or []
                    half_b = None
                    if B.staff_no - 1 < len(grp2):
                        il2 = (grp2[B.staff_no - 1][4] - grp2[B.staff_no - 1][0]) / 4.0
                        m_first = min(by_sys[sid2], key=lambda q: q.number)
                        bd2 = getattr(m_first, "_src_bounds", None)
                        bcx2 = B.src_bbox[0] + B.src_bbox[2] / 2.0
                        xs_ = max(0, int(bcx2 - 4.0 * il2))
                        if bd2 and bd2[0] < 1e8:
                            xs_ = max(xs_, int(bd2[0]))
                        bcy2 = B.src_bbox[1] + B.src_bbox[3] / 2.0
                        ya2, yb2 = (bcy2 - 2.2 * il2, bcy2 - 0.1 * il2) if above else (bcy2 + 0.1 * il2, bcy2 + 2.2 * il2)
                        span2 = int(bcx2) - xs_
                        if span2 > 1.0 * il2:
                            b2 = _scan_arc(gray, grp2, il2, xs_, int(bcx2) + 1, ya2, yb2, above, [tuple(B.src_bbox)],
                                           1.2 * il2, span2 - (B.src_bbox[2] / 2.0 + 1.0 * il2), 0.8 * il2)
                            if b2 is not None:
                                half_b = b2[4]
                    if half_b is not None:
                        arc.src_curve_b = half_b
                    else:
                        arc.no_half_b = True      # 원본에 다음 줄 머리 반쪽이 없다 — 그리지 않는다
                else:
                    arc.src_curve = (x1g, y1g, x1g + 0.25 * dxc, cyc, x2g - 0.25 * dxc, cyc, x2g, y2g)
                arc.auto_added = True
                if kind == "tie":
                    A.tie_start = True
                    B.tie_stop = True
                else:
                    A.slur_start = True
                    B.slur_stop = True
                score.arcs.append(arc)
                linked.add((id(A), id(B)))
                started.add(id(A))
                stopped.add(id(B))
                if not cross:
                    spans_x.append((sid, sn, A.src_bbox[0] + A.src_bbox[2] / 2.0,
                                    B.src_bbox[0] + B.src_bbox[2] / 2.0, above))
                found += 1
    out = [f"원본 곡선을 따라가 붙임줄·이음줄 {found}개를 더 찾아 넣었습니다"] if found else []
    if n_snap:
        out.append(f"곡선 없이 읽힌 붙임줄·이음줄 {n_snap}개에 원본 곡선을 따라가 모양을 맞췄습니다")
    return out


def drop_notes_in_text(score, text_items, staff_groups):
    """[v4.00] PDF 글자(Fine·D.C.·빠르기말 등) 상자 안에 있는 '음표'는 글자를 음표로 잘못 읽은 것 → 지운다.
    (성가 465번 9마디: "Fine"의 F를 16분음표로). 오선에서 1.4칸 넘게 떨어진 머리만(오선 가까이는 진짜 음표일 수 있다)."""
    n = 0
    boxes = _text_boxes(text_items)
    if not boxes:
        return 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        keep = []
        for e in m.elements:
            bad = False
            if e.kind == "note" and e.src_bbox and e.staff_no - 1 < len(grp):
                ys = grp[e.staff_no - 1]
                il = (ys[4] - ys[0]) / 4.0
                cx, cy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
                if (cy < ys[0] - 1.4 * il or cy > ys[4] + 1.4 * il) and \
                        any(a <= cx <= c and b <= cy <= d for a, b, c, d in boxes):
                    bad = True
            if bad:
                n += 1
            else:
                keep.append(e)
        m.elements[:] = keep
    return n


def mark_text_blobs(blobs, text_items, lyric_tokens, lyric_bands=None):
    """[v4.10] 붓 후보(주황 점선)에서 글자를 뺀다: PDF 글자(코드 이름·제목·이동 기호)와 가사 자리에 있는
    미인식 잉크는 기호가 아니라 글자다 — kind를 "text"로 바꿔 표시에서 제외한다(음표 제안·검산에는 영향 없음).
    글자 층이 없는 그림 악보에서는 아무것도 바꾸지 않는다. 반환: 바꾼 개수."""
    boxes = []
    for it in text_items or []:
        t = (it.get("text") or "").strip()
        if not t or it.get("x0") is None:
            continue
        try:
            x0, x1, y, h = float(it["x0"]), float(it["x1"]), float(it["y"]), float(it.get("h") or 0)
        except (TypeError, ValueError, KeyError):
            continue
        if x1 > x0 and h > 0:
            boxes.append((x0 - 0.15 * h, y - 0.3 * h, x1 + 0.15 * h, y + 1.3 * h))
    for tk in lyric_tokens or []:
        t = (tk.get("text") or "").strip()
        try:
            x, y, h = float(tk["x"]), float(tk["y"]), float(tk.get("h") or 0)
        except (TypeError, ValueError, KeyError):
            continue
        if not t or h <= 0:
            continue
        hw = 0.55 * h * max(1, len(t))
        boxes.append((x - hw, y - 0.3 * h, x + hw, y + 1.3 * h))
    # [v6.20] 그림에서 찾은 가사 줄 전체(글자층이 없는 가사·AI가 읽는 가사도 — 이어도사나 '노 [를] 저어')
    boxes += list(lyric_bands or [])
    if not boxes:
        return 0
    n = 0
    for b in blobs:
        if b.get("kind") not in ("other", "dot"):
            continue
        cx, cy = (b["box"][0] + b["box"][2]) / 2.0, (b["box"][1] + b["box"][3]) / 2.0
        if any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in boxes):
            b["kind"] = "text"
            n += 1
    return n


def auto_sigimsae(score, gray, staff_groups, blobs, text_tokens=None):
    """[v6.70] 국악 악보(국악식 박자표를 찾았거나 박자표 없는 곡)에서 인식되지 않은 잉크 가운데 붓이 '요성'(물결선)으로
    분명하게 읽는 것(0.9 이상)을 그 앞 음표에 원본 모양 그대로 붙인다. 퇴성·추성 같은 작은 곡선은 이음줄 조각과
    헷갈릴 수 있어 자동으로 넣지 않는다(붓으로). 서양 악보의 트릴 물결선은 건드리지 않는다. 반환: 넣은 수."""
    from omr_bridge import brush
    # [v8.30] 서양식 박자표가 있는 교과서 민요(진도아리랑·강강술래·사랑가 등)에도 요성 물결선이 음표 아래에 찍힌다 —
    # 그런 곡은 오선 '아래'(맨 아랫줄보다 낮은) 물결선만 받는다(트릴 물결선은 오선 위에 'tr'과 함께라 건드리지 않음)
    below_only = not (getattr(score, "_gugak_boxes", None) or not getattr(score, "time_sig_known", True))
    n_ = 0
    # 물결선은 물결 하나하나가 따로 떨어진 덩어리로 잡힌다(편수대엽: 0.8칸짜리 3개) — 같은 높이에 0.6칸 안으로
    # 이어진 낮은 덩어리들을 한 무리로 묶는다
    pool = [b for b in (blobs or []) if b.get("kind") in ("other", "hidden", "dot", "text")
            and b.get("line") is not None]
    groups_ = []
    for b in sorted(pool, key=lambda q: (q["line"], q["box"][0])):
        grp_ = (staff_groups or {}).get(b["line"]) or []
        if not grp_:
            continue
        il_ = (grp_[0][4] - grp_[0][0]) / 4.0
        x0, y0, x1, y1 = [float(v) for v in b["box"]]
        if y1 - y0 > 1.1 * il_:
            continue
        cyb = (y0 + y1) / 2.0
        g_ = groups_[-1] if groups_ else None
        if g_ and g_["line"] == b["line"] and x0 - g_["box"][2] <= 0.6 * il_ and abs(cyb - g_["cy"]) <= 0.35 * il_:
            gb = g_["box"]
            g_["box"] = [min(gb[0], x0), min(gb[1], y0), max(gb[2], x1), max(gb[3], y1)]
            g_["members"].append(b)
        else:
            groups_.append({"line": b["line"], "box": [x0, y0, x1, y1], "cy": cyb, "members": [b],
                            "measure": b.get("measure")})
    # [v8.30] 오선 아래(맨 아랫줄 0.3칸 아래 ~ 4.5칸)의 물결선은 '설명 안 된 잉크(blobs)' 목록에 들지 않는다(오선 띠 밖) —
    # 원본에서 바로 찾는다: 가로 1.2칸 이상, 키 1.1칸 이하인 잉크 덩어리(붓이 요성 0.9 이상으로 읽을 때만 받음)
    if gray is not None:
        import cv2
        Hh, Ww = gray.shape[:2]
        seen = [tuple(G_["box"]) for G_ in groups_]
        # 가사·글자 상자(PDF 글자) — 겹치면 글자다
        lyr_boxes = []
        for t_ in text_tokens or []:
            try:
                tx0 = float(t_.get("x0", t_.get("x")))
                tx1 = float(t_.get("x1", tx0 + float(t_.get("w") or 0)))
                ty, th_ = float(t_["y"]), float(t_.get("h") or 0)
                lyr_boxes.append((tx0, ty - 0.3 * th_, tx1, ty + 1.3 * th_))
            except Exception:
                pass
        for line, grp_ in (staff_groups or {}).items():
            for ys in grp_ or []:
                il_ = (ys[4] - ys[0]) / 4.0
                if il_ <= 2:
                    continue
                ya_, yb_ = int(ys[4] + 0.3 * il_), int(min(Hh, ys[4] + 4.5 * il_))
                if yb_ - ya_ < il_:
                    continue
                band = (gray[ya_:yb_, :] < 140).astype(np.uint8)
                nl_, lab_, st_, _c_ = cv2.connectedComponentsWithStats(band, 8)
                for j in range(1, nl_):
                    bx_, by_, bw_, bh_, ar_ = (int(v) for v in st_[j])
                    if bw_ < 1.2 * il_ or bh_ > 2.4 * il_ or bh_ < 0.15 * il_ or by_ + bh_ >= band.shape[0] - 1:
                        continue
                    if ar_ > 0.75 * bw_ * bh_:
                        continue                   # 꽉 찬 덩어리(빔·글자 획 뭉치)
                    box_ = [float(bx_), float(ya_ + by_), float(bx_ + bw_), float(ya_ + by_ + bh_)]
                    if any(not (box_[2] < q[0] or q[2] < box_[0] or box_[3] < q[1] or q[3] < box_[1]) for q in seen):
                        continue
                    # 요성은 음 머리 바로 아래(머리 아래 2칸 안, 왼쪽 끝이 머리 근처)에 붙는다 — 더 아래는 가사 글자
                    if not any(e_h.kind == "note" and e_h.src_bbox and e_h.staff_no == grp_.index(ys) + 1
                               and abs(e_h.src_bbox[0] + e_h.src_bbox[2] / 2.0 - box_[0]) <= 1.6 * il_
                               and -0.5 * il_ <= box_[1] - (e_h.src_bbox[1] + e_h.src_bbox[3]) <= 2.0 * il_
                               for m_h in score.measures if m_h.system == line for e_h in m_h.elements):
                        continue
                    # 가사 글자 자리(PDF 글자)와 겹치면 가사다
                    if any(min(box_[2], b_[2]) - max(box_[0], b_[0]) > 0.3 * (box_[2] - box_[0])
                           and min(box_[3], b_[3]) - max(box_[1], b_[1]) > 0.3 * (box_[3] - box_[1]) for b_ in lyr_boxes):
                        continue
                    groups_.append({"line": line, "box": box_, "cy": (box_[1] + box_[3]) / 2.0, "members": [],
                                    "measure": None})
                if below_only:
                    continue
                # [v10.02] 오선 위의 물결선도 원본에서 바로 찾는다 — 이음줄·빔 가까이에 있으면 '설명 안 된 잉크'에 들지 않았다(수심가 5마디)
                ya_, yb_ = int(max(0, ys[0] - 6.0 * il_)), int(max(0, ys[0] - 0.3 * il_))
                band = (gray[ya_:yb_, :] < 140).astype(np.uint8)
                if band.shape[0] < il_:
                    continue
                nl_, lab_, st_, _c_ = cv2.connectedComponentsWithStats(band, 8)
                for j in range(1, nl_):
                    bx_, by_, bw_, bh_, ar_ = (int(v) for v in st_[j])
                    if bw_ < 2.5 * il_ or not 0.25 * il_ <= bh_ <= 1.1 * il_ or by_ == 0 or ar_ > 0.75 * bw_ * bh_:
                        continue
                    box_ = [float(bx_), float(ya_ + by_), float(bx_ + bw_), float(ya_ + by_ + bh_)]
                    if any(not (box_[2] < q[0] or q[2] < box_[0] or box_[3] < q[1] or q[3] < box_[1]) for q in seen) or any(
                            min(box_[2], b_[2]) - max(box_[0], b_[0]) > 0.3 * (box_[2] - box_[0])
                            and min(box_[3], b_[3]) - max(box_[1], b_[1]) > 0.3 * (box_[3] - box_[1]) for b_ in lyr_boxes):
                        continue
                    groups_.append({"line": line, "box": box_, "cy": (box_[1] + box_[3]) / 2.0, "members": [], "measure": None})
    for G in groups_:
        x0, y0, x1, y1 = G["box"]
        line = G["line"]
        grp = (staff_groups or {}).get(line) or []
        if not grp:
            continue
        il = (grp[0][4] - grp[0][0]) / 4.0
        if il <= 2 or (x1 - x0) < 1.2 * il or (y1 - y0) > 2.4 * il:
            continue
        cy = (y0 + y1) / 2.0
        if below_only:
            # 어느 보표 맨 아랫줄보다 아래, 그 보표 아래 3칸 안(가사 줄 위)
            if not any(g_[4] + 0.2 * il < y0 and cy < g_[4] + 4.5 * il for g_ in grp):
                continue
        strokes = [[(x0, cy), (x1, cy)]]
        heads = []
        notes_ = []
        m_ = None
        for m in score.measures:
            if m.system != line:
                continue
            for e in m.elements:
                if e.kind == "note" and e.src_bbox:
                    heads.append(tuple(e.src_bbox))
                    notes_.append((m, e))
        res = brush.analyze(gray, strokes, max(3.0, (y1 - y0) / 2.0 + 0.3 * il), grp, heads, il)
        if not res or res["cands"][0][0] != "yoseong" or res["cands"][0][1] < 0.9:
            continue
        gx0, gy0, gx1, gy1 = res["geom"]["box"]
        tcx, tcy = (gx0 + gx1) / 2.0, (gy0 + gy1) / 2.0
        cand = [(m, e) for m, e in notes_
                if gx0 - 3.0 * il <= e.src_bbox[0] + e.src_bbox[2] / 2.0 <= gx1
                and not any(a.get("kind") == "yoseong" for a in (e.articulations or []))]
        if not cand:
            continue
        m, e = min(cand, key=lambda t: abs(t[1].src_bbox[0] + t[1].src_bbox[2] / 2.0 - gx0)
                   + 0.3 * abs(t[1].src_bbox[1] + t[1].src_bbox[3] / 2.0 - tcy))
        hx = e.src_bbox[0] + e.src_bbox[2] / 2.0
        hy = e.src_bbox[1] + e.src_bbox[3] / 2.0
        if any(a.get("kind") == "yoseong" for a in (e.articulations or [])):
            for q in G["members"]:
                q["kind"] = "done"
            continue
        poly = [[(px - hx, py - hy) for px, py in c_] for c_ in (res["geom"].get("shape") or [])]
        e.articulations = list(e.articulations or []) + [
            {"kind": "yoseong", "above": tcy < hy, "dx": tcx - hx, "dy": tcy - hy, "poly": poly,
             "w": float(gx1 - gx0)}]
        for q in G["members"]:
            q["kind"] = "done"
        n_ += 1
    return n_


def mark_nonmusic_blobs(blobs, gray, staff_groups):
    """[v6.50] '오인식 표시는 음악 기호에만' — 글자 띠로 못 거른 나머지를 모양·자리로 거른다(kind → "text").
      · 자리: 가장 가까운 보표의 위 5칸·아래 4.5칸 밖(제목·꼬리말·가사 아래 글자 등)
      · 회색: 덩어리 잉크의 가운데 밝기가 회색(75 이상) — 회색 타원 속 글자('그렇지')·바탕 무늬
      · 글자 줄: 오선 밖에서 비슷한 높이의 다른 덩어리와 가로로 나란히(같은 높이 띠) 2개 이상
    반환: 바꾼 개수."""
    if gray is None or not blobs:
        return 0
    H, W = gray.shape[:2]
    staves = []
    for line, grp in (staff_groups or {}).items():
        for ys in grp or []:
            staves.append((line, ys[0], ys[4], (ys[4] - ys[0]) / 4.0))
    if not staves:
        return 0
    n = 0
    cand = [b for b in blobs if b.get("kind") in ("other", "dot", "hidden")]
    info = []
    for b in cand:
        x0, y0, x1, y1 = [int(v) for v in b["box"]]
        cy = (y0 + y1) / 2.0
        top, bot, il = min(((t, bo, i) for _l, t, bo, i in staves),
                           key=lambda q: 0 if q[0] <= cy <= q[1] else min(abs(cy - q[0]), abs(cy - q[1])))
        out_zone = cy < top - 5.0 * il or cy > bot + 4.5 * il
        reg = gray[max(0, y0):min(H, y1 + 1), max(0, x0):min(W, x1 + 1)]
        px = reg[reg < 200]
        greyish = px.size >= 8 and float(np.median(px)) >= 75
        outside = cy < top - 0.6 * il or cy > bot + 0.6 * il
        info.append((b, out_zone or greyish, outside, y0, y1, il, x0, x1))
    for i, (b, bad, outside, y0, y1, il, x0, x1) in enumerate(info):
        if not bad and outside:
            h = y1 - y0
            row = [q for j, q in enumerate(info) if j != i and q[2]
                   and abs((q[3] + q[4]) / 2.0 - (y0 + y1) / 2.0) <= 0.4 * max(h, 1)
                   and 0.5 * h <= q[4] - q[3] <= 2.0 * max(h, 1)
                   and min(abs(q[6] - x1), abs(x0 - q[7])) <= 2.5 * il]
            bad = len(row) >= 1 and h <= 2.2 * il
        if bad:
            b["kind"] = "text"
            n += 1
    return n


def _text_boxes(text_items, min_chars=3):
    """글자 3자 이상인 PDF 글자 항목의 상자 [(x0, y0, x1, y1)] (위아래 1/4 글자 높이 여유)."""
    boxes = []
    for it in text_items or []:
        t = (it.get("text") or "").strip()
        if sum(ch.isalnum() for ch in t) < min_chars or it.get("x0") is None:
            continue
        try:
            x0, x1, y, h = float(it["x0"]), float(it["x1"]), float(it["y"]), float(it.get("h") or 0)
        except (TypeError, ValueError, KeyError):
            continue
        if x1 > x0 and h > 0:
            boxes.append((x0, y - 0.25 * h, x1, y + 1.25 * h))
    return boxes


def _fix_ledger_half(score, m, e, gray, staff_groups):
    """[v6.30] 덧줄에 걸린 꽉 찬 머리를 한 칸 위 빈 머리(2분)로 읽음(성가 195번 아멘: C#4 4분 → D4 2분 + 이음줄을
    붙임줄로). 깎아 낸 몸통이 남으면 꽉 찬 머리다 → 자리·길이를 고치고, 음높이가 달라졌으면 붙임줄을 이음줄로."""
    if not _repitch_by_ink(score, m, e, gray, staff_groups):
        return False
    e.duration_base = 4
    for a in getattr(score, "arcs", []) or []:
        if (a.start is e or a.stop is e) and a.kind == "tie" and a.start.step != a.stop.step:
            a.kind = "slur"
            a.start.tie_start = a.stop.tie_stop = False
            a.start.slur_start = a.stop.slur_stop = True
    if e.tie_start:
        nx_ = [o for o in m.elements if o.kind == "note" and o.src_x and e.src_x
               and o.src_x > e.src_x and o.staff_no == e.staff_no]
        if nx_:
            nn_ = min(nx_, key=lambda o: o.src_x)
            if nn_.step != e.step:
                nn_.tie_stop = False
                e.tie_start = False
    return True


def _repitch_by_ink(score, m, e, gray, staff_groups):
    """[v4.00] 꽉 찬 머리의 실제 세로 자리를 원본에서 다시 재서, 적힌 음높이와 한 칸(2도) 어긋나 있으면 바로잡는다.
    (성가 480번 끝 음: 덧줄에 걸린 C4를 Audiveris가 D4 2분음표로 — 덧줄 때문에 머리 상자가 위로 밀림)"""
    from score.model import _alter_map
    grp = (staff_groups or {}).get(m.system) or []
    if not e.src_bbox or e.staff_no - 1 >= len(grp):
        return False
    ys = grp[e.staff_no - 1]
    il = (ys[4] - ys[0]) / 4.0
    H, W = gray.shape[:2]
    x0, y0, w, h = e.src_bbox
    xa, xb = int(max(0, x0 - 0.7 * il)), int(min(W, x0 + w + 0.7 * il))
    ya, yb = int(max(0, y0 - 0.9 * il)), int(min(H, y0 + h + 0.9 * il))
    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.7 * il)) | 1, max(3, int(0.55 * il)) | 1))
    body = cv2.erode(reg, k)
    yy, xx = np.nonzero(body)
    if len(yy) < 3:
        return False
    cy = ya + float(yy.mean())
    old_pos = int(round(((y0 + h / 2.0) - ys[0]) / (il / 2.0)))
    new_pos = (cy - ys[0]) / (il / 2.0)
    if abs(new_pos - round(new_pos)) > 0.3:
        return False
    d = int(round(new_pos)) - old_pos
    if abs(d) != 1:
        return False
    dia = _STEP.index(e.step) + 7 * e.octave - d            # 아래로 한 칸 = 한 음 아래
    e.step, e.octave = _STEP[dia % 7], dia // 7
    e.alter = _alter_map(score.key_at(m.number)).get(e.step, 0)
    e.accidental = None
    e.src_bbox = (int(xa + xx.min() - 0.35 * il), int(cy - h / 2.0), w, h)
    e.src_x = e.src_bbox[0]
    return True


def refit_ok_measures(score, blobs, img_bgr, staff_groups, scale=1.0):
    """[v7.00] 검산은 우연히 맞았지만 읽히지 않은 음표 머리가 남은 마디: 4분음표로 읽힌 음의 꼬리를 원본 잉크로
    다시 세어(8분·16분) 길이를 줄이고, 남은 머리를 음표로, 읽히지 않은 쉼표를 쉼표로 넣어 본다. 다 넣은 뒤에도
    마디가 정확히 맞을 때만 둔다(노래로 배우는 음악사 43마디: 꼬리 달린 16분음표 둘을 4분음표 둘로 읽어 3박이
    4박처럼 보였고, 뒤의 8분음표·8분쉼표·8분음표가 빠져 있었다)."""
    from score import editing as ed
    gray = _gray(img_bgr, scale)
    good = ("ok", "anacrusis", "time_change")
    out = []
    heads = {}
    for b in blobs or []:
        if b.get("kind") == "head" and b.get("measure") is not None:
            heads.setdefault(b["measure"], []).append(b)
    for num in sorted(heads):
        m = next((mm for mm in score.measures if mm.number == num), None)
        if m is None or getattr(m, "free_meter", False):
            continue
        if (ed.validate(score).get(num) or ("",))[0] not in good:
            continue
        if any(q["measure"] == num for q in (score.suggestions or [])):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        cand = []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or e.duration_base not in (4, 8) or e.dotted or not e.src_bbox \
                    or e.staff_no - 1 >= len(grp) or getattr(e, "chord_group", -1) not in (-1, None) \
                    or (e.beam_group is not None and e.beam_group >= 0):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            fb = _flag_base(gray, e, il)                  # [v7.13] 32분까지
            if fb in (8, 16, 32) and fb > e.duration_base:
                cand.append((e, fb))
        if not cand:
            continue
        saved = {id(e): (e.voice_no, e.chord_group, e.duration_base) for e in m.elements}
        saved_el = list(m.elements)
        saved_uh = dict(getattr(m, "unexplained_heads", None) or {})
        saved_sugs = list(score.suggestions or [])
        for e, b in cand:
            e.duration_base = b
        added = []
        for hb in sorted(heads[num], key=lambda q: q["box"][0]):
            hb["_refit"] = True              # 넣은 뒤 마디 검산으로 확인하므로 줄 가운데 마디의 끝 줄기도 받는다
            try:
                qs = make_suggestions(score, [hb], img_bgr, staff_groups, scale)
            except Exception:
                qs = []
            hb.pop("_refit", None)
            for q in qs:
                if q.get("kind") != "grace":
                    added.append(accept_suggestion(score, q))
        for _k in range(3):
            if (ed.validate(score).get(num) or ("",))[0] != "under":
                break
            try:
                if not recover_rests(score, gray, staff_groups, only=num):
                    break
            except Exception:
                break
        if added and (ed.validate(score).get(num) or ("",))[0] in good:
            for el in added:
                el.auto_added = True
            for hb in heads[num]:
                hb["kind"] = "done"
            m.unexplained_heads = {}
            out.append(num)
            continue
        m.elements[:] = saved_el
        for e in m.elements:
            e.voice_no, e.chord_group, e.duration_base = saved[id(e)]
        m.unexplained_heads = saved_uh
        score.suggestions = saved_sugs
    return [f"꼬리를 다시 세어 길이를 고치고 빠진 음표·쉼표를 넣었습니다: {', '.join(str(n) for n in out)}마디"] if out else []


def _half_beam(gray, e, il, lv):
    """[v9.50] 온 빔 안쪽에 붙은 반쪽 빔(점8분+16분의 16분 — 오 내 사랑 21마디)이 있는가. 기둥 한쪽 옆 0.15~0.45칸에 굵은 토막이
    온 빔보다 하나 더 있고, 1.4칸 밖에는 없을 때."""
    H, W = gray.shape[:2]
    sx, y0, y1 = e.src_stem
    up = (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (y0 + y1) / 2.0
    ya, yb = (int(y0 - 0.5 * il), int(y0 + 2.1 * il)) if up else (int(y1 - 2.1 * il), int(y1 + 0.5 * il))
    ya, yb = max(0, ya), min(H, yb)
    if yb - ya < il:
        return False

    def runs(x):
        if not 1 <= x < W - 1:
            return None
        col = (gray[ya:yb, x - 1:x + 2] < 140).all(axis=1)
        n, k = 0, 0
        for v in list(col) + [False]:
            if v:
                k += 1
            else:
                if 0.25 * il <= k <= 0.8 * il:
                    n += 1
                elif k > 0.8 * il:
                    return None
                k = 0
        return n
    for sd in (-1, 1):
        near = [runs(int(round(sx + sd * f * il))) for f in (0.2, 0.3, 0.45)]
        far = runs(int(round(sx + sd * 1.4 * il)))
        if None in near or far is None:
            continue
        if min(near) == lv + 1 and far == lv:
            return True
    return False


def _ink_len(gray, e, il):
    """(길이, 점) — 원본에서 잰 값. 모르면 None."""
    H, W = gray.shape[:2]
    x0, y0, w, h = e.src_bbox
    inner, _r = _head_ink(gray, (x0, y0, x0 + w, y0 + h))
    st_ = getattr(e, "src_stem", None)
    if not st_:
        return None
    if inner < 0.75 and e.duration_base in (1, 2):
        base = e.duration_base
    else:
        lv = _beam_at_stem(gray, e, il)
        if lv and e.duration_base >= 8 and (e.beam_group is not None and e.beam_group >= 0):
            base = e.duration_base                         # 빔에 묶인 음은 읽은 값을 믿는다(반쪽 빔은 한 칸보다 짧아 못 센다)
        elif lv:
            base = {1: 8, 2: 16}.get(lv + (1 if _half_beam(gray, e, il, lv) else 0), 32)
        else:
            base = _flag_base(gray, e, il)
    cy = y0 + h / 2.0
    xa, xb = int(x0 + w + 0.05 * il), int(min(W, x0 + w + 1.7 * il))
    ya, yb = int(max(0, cy - 0.95 * il)), int(min(H, cy + 0.6 * il))
    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    n, _l, st, _c = _ccs(reg, 8)
    dots = sum(1 for j in range(1, n)
               if 0.22 * il <= st[j][2] <= 0.6 * il and 0.22 * il <= st[j][3] <= 0.6 * il
               and abs(st[j][2] - st[j][3]) <= 0.15 * il and st[j][4] >= 0.6 * st[j][2] * st[j][3]
               and st[j][0] > 0 and st[j][1] > 0
               and st[j][0] + st[j][2] < reg.shape[1] and st[j][1] + st[j][3] < reg.shape[0])
    return base, dots

def _flag_touches(gray, e, il):
    """[v9.40] 꼬리 잉크가 기둥에 실제로 붙어 있는가 — 기둥 끝 옆의 코드 글자를 꼬리로 센 일이 있다(성가 292번 6마디).
    기둥 끝 0.15칸 안쪽부터 2.6칸까지에서, 오선처럼 얇은 가로줄을 걷은 뒤 기둥과 이어진 잉크가 오른쪽으로 0.5칸 넘게 뻗으면 참."""
    st_ = getattr(e, "src_stem", None)
    if not st_ or not e.src_bbox:
        return False
    H, W = gray.shape[:2]
    sx, y0, y1 = st_
    up = (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (y0 + y1) / 2.0
    if up:
        ya, yb = int(y0 + 0.15 * il), int(min(y0 + 2.6 * il, e.src_bbox[1] - 0.1 * il))
    else:
        ya, yb = int(max(y1 - 2.6 * il, e.src_bbox[1] + e.src_bbox[3] + 0.1 * il)), int(y1 - 0.15 * il)
    xa, xb = int(max(0, sx - 0.12 * il)), int(min(W, sx + 1.3 * il))
    if yb - ya < 0.5 * il or xb - xa < 3:
        return False
    reg = (gray[max(0, ya):min(H, yb), xa:xb] < 140).astype(np.uint8)
    thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(2, int(0.17 * il)), 1), np.uint8))
    n, lab, stt, _c = _ccs(thick, 8)
    k = max(2, int(0.26 * il))
    ids = {int(v) for v in np.unique(lab[:, :k]) if v}
    return any(stt[j][0] + stt[j][2] - 0.12 * il >= 0.5 * il for j in ids)


def _find_stem(gray, box, il):
    """머리 상자에 붙은 기둥 (x, 위 y, 아래 y) — 오른쪽 위로 또는 왼쪽 아래로 1.8칸 넘게 이어진 세로 잉크."""
    H, W = gray.shape[:2]
    x0, y0, w, h = box
    cy = int(y0 + h / 2.0)
    best = None
    for up, xa, xb in ((True, x0 + w - 0.35 * il, x0 + w + 0.2 * il), (False, x0 - 0.2 * il, x0 + 0.35 * il)):
        for x in range(int(xa), int(xb) + 1):
            if not 0 <= x < W:
                continue
            y, miss, end = cy, 0, cy
            while 0 <= y < H and miss <= 2:
                if gray[y, x] < 140:
                    end, miss = y, 0
                else:
                    miss += 1
                y += -1 if up else 1
            L = abs(end - cy)
            if L >= 1.8 * il and (best is None or L > best[0]):
                best = (L, (x, end, cy) if up else (x, cy, end))
    return best[1] if best else None

def _new_note_at(score, hb, m, sn, ys, il):
    from score.model import Element, _alter_map
    x0, y0, x1, y1 = hb["box"]
    offs = sorted(o.octave * 7 + _STEP.index(o.step) - (ys[4] - (o.src_bbox[1] + o.src_bbox[3] / 2.0)) / (il / 2.0)
                  for q in score.measures if q.system == m.system for o in q.elements
                  if o.kind == "note" and o.src_bbox and o.staff_no == sn)
    if len(offs) < 4:
        return None
    pos = (ys[4] - (y0 + y1) / 2.0) / (il / 2.0)
    dia = int(round(pos)) + int(round(offs[len(offs) // 2]))
    step, octave = _STEP[dia % 7], dia // 7
    return Element(kind="note", duration_base=2 if hb.get("hollow") else 4, dotted=False, step=step, octave=octave,
                   alter=_alter_map(score.key_at(m.number)).get(step, 0),
                   src_bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)), src_x=int(x0), staff_no=sn, synthetic=True)


def reread_measures(score, blobs, img_bgr, staff_groups, scale=1.0, _dbg=None):
    """[v9.20] 마디 다시 읽기. 읽지 못한 머리가 남은 마디는, 빠진 음만큼 다른 음의 길이가 틀려 합이 우연히 맞기도 한다
    (교과서 ac42540e 16마디: 16분·8분 다섯을 4분으로 읽어 4박, 뒤의 음 셋이 빠짐 / Reality 13·14·21마디: 셋잇단 3을 놓쳐
    4.0박이 되고 마지막 8분음표가 빠짐). refit_ok_measures는 꼬리만 늘려 보아 이런 마디를 풀지 못했다.
    남은 머리를 모두 넣고, 음마다 길이(꼬리·빔 줄 수·점)와 셋잇단(원본의 숫자 3)을 처음부터 원본에서 다시 재어
    합이 박자와 정확히 맞을 때만 바꾼다. 원본이 박자보다 길게 인쇄된 마디(성가 469번 1·3마디)는 이미 읽힌 음의 길이가
    모두 원본과 같을 때 빠진 음을 원본대로 넣는다. 한 성부·화음 없는 보표에서만. 반환: 알림 문구."""
    from . import brush
    from score import editing as ed
    gray = _gray(img_bgr, scale)
    H, W = gray.shape[:2]
    good = ("ok", "anacrusis", "time_change")
    heads = {}
    ws_ = sorted(e.src_bbox[2] for m in score.measures for e in m.elements if e.kind == "note" and not e.is_grace and e.src_bbox
                 and e.src_bbox[2] and not getattr(e, "cue", None))
    wm_ = ws_[len(ws_) // 2] if ws_ else 0
    for b in blobs or []:
        if b.get("kind") == "head" and b.get("measure") is not None and not b.get("small") \
                and b["box"][2] - b["box"][0] >= 0.72 * wm_:       # [v10.0] 꾸밈음의 작은 머리(초수대엽 2마디)는 박에 넣지 않는다
            heads.setdefault(b["measure"], []).append(b)
    # 빠진 머리가 없어도 박이 틀린 마디는 같은 방법으로 다시 읽어 본다(Reality 5마디 점16분, 18마디 놓친 꼬리+셋잇단)
    for m in score.measures:
        if (ed.validate(score).get(m.number) or ("ok",))[0] in ("over", "under"):
            heads.setdefault(m.number, [])
    done, longer = [], []

    ink_len = lambda e, il: _ink_len(gray, e, il)
    find_stem = lambda box, il: _find_stem(gray, box, il)
    new_note = lambda hb, m, sn, ys, il: _new_note_at(score, hb, m, sn, ys, il)

    for num in sorted(heads):
        m = next((q for q in score.measures if q.number == num), None)
        if m is None or getattr(m, "free_meter", False) or not getattr(score, "time_sig_known", True):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        sns = {b.get("staff_no", 1) for b in heads[num]} or {e.staff_no for e in m.elements}
        if len(sns) != 1:
            continue
        sn = sns.pop()
        if sn - 1 >= len(grp):
            continue
        ys = grp[sn - 1]
        il = (ys[4] - ys[0]) / 4.0
        mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
        if not mine or any(getattr(e, "chord_group", -1) not in (-1, None) or not e.src_bbox for e in mine) \
                or len({e.voice_no for e in mine}) != 1:
            continue
        xs = sorted([e.src_bbox[0] + e.src_bbox[2] / 2.0 for e in mine if e.kind == "note"]
                    + [(b["box"][0] + b["box"][2]) / 2.0 for b in heads[num]])
        if any(b_ - a_ < 0.9 * il for a_, b_ in zip(xs, xs[1:])):
            continue                                       # 겹친 머리(화음·다른 성부)
        st0 = ed.validate(score).get(num) or ("",)
        saved_el = list(m.elements)
        saved = [(e, e.duration_base, e.dotted, e.double_dot, e.in_triplet, e.tup_actual, e.tup_normal, e.voice_no)
                 for e in m.elements]
        saved_uh = dict(getattr(m, "unexplained_heads", None) or {})
        saved_sg = list(score.suggestions or [])
        added = []
        tsx = getattr(m, "ts_src_x", None)                 # 박자표 숫자(9 등)를 음표 머리로 읽은 것은 뺀다(첫사랑 25마디)
        fake = [e for e in mine if tsx is not None and e.kind == "note"
                and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - tsx) < 0.9 * il]
        if fake:
            mine = [e for e in mine if e not in fake]
            m.elements[:] = [e for e in m.elements if not any(e is q for q in fake)]
            if not mine:
                m.elements[:] = saved_el
                continue
        for hb in sorted(heads[num], key=lambda q: q["box"][0]):
            hb["_refit"] = True
            have = [q for q in (score.suggestions or []) if q.get("blob") is hb and q.get("kind") != "grace"]
            try:
                qs = have or [q for q in make_suggestions(score, [hb], img_bgr, staff_groups, scale)
                              if q.get("kind") != "grace"]
            except Exception:
                qs = []
            hb.pop("_refit", None)
            if not qs or qs[0].get("chord_with") is not None:
                el = new_note(hb, m, sn, ys, il)           # 제안은 지금 (틀린) 박자를 믿고 자리를 정해 못 만들 때가 있다
                qs = [{"element": el}] if el is not None else []
            for q in qs[:1]:
                el = q["element"]
                el.suggested = False
                el.voice_no, el.chord_group = mine[0].voice_no, -1
                if not getattr(el, "src_stem", None) and el.src_bbox:
                    el.src_stem = find_stem(el.src_bbox, il)
                m.elements.append(el)
                added.append((el, q))

        def undo():
            m.elements[:] = saved_el
            for e, d, dt, dd, tr, ta, tn, v in saved:
                e.duration_base, e.dotted, e.double_dot, e.in_triplet = d, dt, dd, tr
                e.tup_actual, e.tup_normal, e.voice_no = ta, tn, v
            m.unexplained_heads = saved_uh
            score.suggestions = saved_sg
        if len(added) != len(heads[num]):
            if _dbg is not None:
                _dbg.append((num, "add", len(added), len(heads[num])))
            undo()
            for el, _q in added:
                el.suggested = True
            continue
        seq = sorted(mine + [el for el, _q in added], key=lambda e: e.src_bbox[0])
        lens, bad = {}, False
        for e in seq:
            if e.kind != "note":
                continue
            if not getattr(e, "src_stem", None) and e.duration_base != 1:
                e.src_stem = find_stem(e.src_bbox, il)     # 앞 단계가 기둥 정보 없이 되살린 음
            if not getattr(e, "src_stem", None) and any(e is el for el, _q in added) and e.duration_base == 2:
                e.duration_base = 1                        # [v9.43] 속 빈 머리에 기둥이 없으면 온음표(성가 420번 끝)
            v = (1, 2 if e.double_dot else 1 if e.dotted else 0) if e.duration_base == 1 else ink_len(e, il)
            if v is None or v[0] is None or v[1] > 2:
                bad = True
                break
            lens[id(e)] = v
        if not bad:                                        # [v9.43] 코드 글자에 가린 빔(성가 241번 16마디)
            for k_, d_ in _paired_lengths(gray, seq, il).items():
                if lens.get(k_, (0, 0))[0] in (4, 16) and d_ == 8:
                    lens[k_] = (8, lens[k_][1])
        if _dbg is not None:
            _dbg.append((num, st0[0], bad, [(e.kind, e.duration_base, e.dotted, lens.get(id(e))) for e in seq]))
        if bad:
            undo()
            for el, _q in added:
                el.suggested = True
            continue
        same = all(lens[id(e)] == (e.duration_base, 2 if e.double_dot else 1 if e.dotted else 0)
                   for e in mine if e.kind == "note")
        had_trip = any(e.in_triplet for e in mine)
        for e in seq:
            if e.kind == "note":
                e.duration_base = lens[id(e)][0]
                e.dotted, e.double_dot = lens[id(e)][1] >= 1, lens[id(e)][1] == 2
            e.in_triplet = False
        cap = ed._capacity_of(score, m)

        def total():
            return sum(e.quarter_length() for e in seq)
        ok = abs(total() - cap) < 1e-6
        if not ok and seq[-1].kind == "note" and seq[-1].dotted and m.end_barline in ("repeat_end", "repeat_both"):
            seq[-1].dotted = seq[-1].double_dot = False      # 끝 음 옆 도돌이표 점을 점음표로 본 것
            ok = abs(total() - cap) < 1e-6
            if not ok and total() < cap:
                seq[-1].dotted = True
        if not ok and total() > cap:
            # 원본의 숫자 3 아래 이웃한 음들을 셋잇단으로
            hits = []
            for ya, yb in ((ys[0] - 4.5 * il, ys[0] - 0.1 * il), (ys[4] + 0.1 * il, ys[4] + 4.5 * il)):
                ya, yb = int(max(0, ya)), int(min(H, yb))
                for i in range(len(seq)):
                    for k in (2, 3, 4):
                        run = seq[i:i + k]
                        if len(run) < k or any(e.dotted for e in run):
                            continue
                        T = sum(e.quarter_length() for e in run)
                        if T not in (0.75, 1.5, 3.0) or max(e.duration_base for e in run) < 4:
                            continue
                        xa = int(max(0, run[0].src_bbox[0] - 0.3 * il))
                        xb = int(min(W, run[-1].src_bbox[0] + run[-1].src_bbox[2] + 0.8 * il))
                        tp = brush.find_tuplet3(gray[ya:yb, xa:xb] < 140, il) if yb - ya > il else None
                        if tp is None or tp[0] < 0.75:
                            continue
                        off = abs(tp[1] - (xb - xa) / 2.0) / float(xb - xa)
                        if off <= 0.2:
                            hits.append((off, i, i + k, T, (round((xa + tp[1]) / il), ya)))
            hits.sort(key=lambda t: t[0])
            used, digits = set(), set()
            for off, i, j, T, dg in hits:
                if total() - cap < 1e-6:
                    break
                if used & set(range(i, j)) or any(abs(dg[0] - q[0]) <= 1 and dg[1] == q[1] for q in digits):
                    continue
                if T / 3.0 > total() - cap + 1e-6:
                    continue
                used |= set(range(i, j))
                digits.add(dg)
                for e in seq[i:j]:
                    e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
            ok = abs(total() - cap) < 1e-6
        if not ok and total() < cap:
            for _k in range(3):                            # 길이를 바로잡으니 모자라면 빠진 쉼표도 찾는다
                n0 = len(m.elements)
                try:
                    recover_rests(score, gray, staff_groups, only=num)
                except Exception:
                    break
                if len(m.elements) == n0:
                    break
            seq = sorted((e for e in m.elements if e.staff_no == sn and not e.is_grace), key=lambda e: e.src_x or 0)
            ok = abs(total() - cap) < 1e-6
        if ok:
            ok = (ed.validate(score).get(num) or ("",))[0] in good
        long_print = False
        # [v9.43] 넘친 만큼 Audiveris가 마디 끝 음들을 버려 '맞음'으로 보이는 마디(성가 076·319·420번: 원본이 5박·3박)
        tail = st0[0] == "ok" and total() > cap and added and all(
            el.src_bbox[0] > max(e.src_bbox[0] for e in mine) and lens[id(el)][1] == 0 for el, _q in added)
        if tail:                                           # 새로 나뉜 빈 다음 마디의 음(음악사 14·15마디)은 넘친 음이 아니다
            bd_ = getattr(m, "_src_bounds", None)
            nx_ = next((q for q in score.measures if q.number == num + 1), None)
            # [v9.45] 합이 박자의 정수 배여도(성가 430번 끝 낭송 마디: 마디선 없이 8박) 그 사이에 마디선이 없으면 받는다
            mult_ = abs(total() / cap - round(total() / cap)) <= 1e-6
            tail = not (nx_ is not None and not nx_.elements) and (not mult_ or (nx_ is None and bd_)) and (
                not bd_ or all(el.src_bbox[0] + el.src_bbox[2] / 2.0 < bd_[1] for el, _q in added))
        if not ok and added and (st0[0] == "over" or tail) and same and not had_trip and not any(e.in_triplet for e in seq):
            ok = long_print = True                         # 원본이 박자보다 길게 인쇄됨 — 원본대로
        if not ok:
            undo()
            for el, _q in added:
                el.suggested = True
            continue
        for el, q in added:
            el.auto_added = True
            if q in (score.suggestions or []):
                score.suggestions.remove(q)
        for hb in heads[num]:
            hb["kind"] = "done"
        m.unexplained_heads = {}
        (longer if long_print else done).append(num)
    out = []
    if done:
        out.append("빠진 머리가 있던 마디의 길이·셋잇단을 원본에서 처음부터 다시 읽었습니다: "
                   + ", ".join(str(n) for n in done) + "마디")
    if longer:
        out.append("원본이 박자보다 길게 인쇄된 마디에 빠진 음을 원본대로 넣었습니다: "
                   + ", ".join(str(n) for n in longer) + "마디")
    return out


def _gap_rests(gray, els, ys, il, xl, xr):
    """[v9.50] 한 성부 마디의 빈 자리에 찍힌 4분·8분·16분쉼표(글꼴 모양 0.72 이상). 반환 [(x, y, w, h, 길이)]."""
    from . import brush
    H, W = gray.shape[:2]
    have = [(e.src_bbox[0] - 0.15 * il, e.src_bbox[0] + e.src_bbox[2] + 0.15 * il) for e in els if e.src_bbox]
    ya, yb = int(max(0, ys[0] - 0.3 * il)), int(min(H, ys[4] + 0.3 * il))
    xa, xb = int(max(0, xl + 0.25 * il)), int(min(W, xr - 0.25 * il))
    if xb - xa < il:
        return []
    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.6 * il)), 1)))
    thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(2, int(0.28 * il)), 1), np.uint8))
    clean = cv2.morphologyEx(reg & ~(wide & ~thick & 1), cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    n, _l, st, _c = _ccs(clean, 8)
    out = []
    for j in range(1, n):
        bx, by, bw, bh = [int(v) for v in st[j][:4]]
        if not (1.4 * il <= bh <= 3.4 * il and 0.6 * il <= bw <= 1.6 * il):
            continue
        if any(xa + bx + bw > a and xa + bx < b for a, b in have):
            continue
        ink = reg[by:by + bh, bx:bx + bw].astype(bool)
        sc = {}
        for base, ch in _REST_GLYPH.items():
            for f in (0.8, 0.9, 1.0, 1.1, 1.2):
                t = brush._template(ch, 4 * il * f)
                if t is not None and 0.7 <= t.shape[0] / max(1, bh) <= 1.4 and 0.6 <= t.shape[1] / max(1, bw) <= 1.6:
                    sc[base] = max(sc.get(base, 0.0), brush._iou_centered(ink, t))
        r = sorted(((v, k) for k, v in sc.items()), reverse=True)
        if r and r[0][0] >= 0.72 and (len(r) < 2 or r[0][0] - r[1][0] >= 0.08):
            # 음 바로 앞의 임시표(♭의 아래 고리가 8분쉼표와 닮음 — Reality 3마디)는 쉼표가 아니다
            if by == 0 or any(0 <= e.src_bbox[0] - (xa + bx + bw) <= 0.7 * il and e.kind == "note" and (
                    e.accidental or max(brush.match_templates(ink, il).get(k, 0.0) for k in ("flat", "sharp", "natural")) >= 0.6)
                    for e in els if e.src_bbox):
                continue
            out.append((xa + bx, ya + by, bw, bh, r[0][1]))
    return out


def _own_stem(gray, el, others, il):
    """[v9.50] 옆 성부 머리와 붙은 머리의 제 기둥(그대 있는 곳까지 23마디: 위 성부 기둥과 0.2칸 떨어진 아래 기둥을 위 성부
    것으로 잡아 화음으로 묶었다). 왼쪽 옆이면 아래로, 오른쪽 옆이면 위로 2.2칸 넘게 뻗은 줄 중 남의 기둥이 아닌 것."""
    H, W = gray.shape[:2]
    x0, y0, w, h = [int(v) for v in el.src_bbox]
    near = [o for o in others if o.kind == "note" and o.src_bbox and getattr(o, "src_stem", None)
            and abs(o.src_bbox[0] - x0) < 1.6 * w and 0.3 * il < abs(o.src_bbox[1] - y0) < 1.7 * il]
    if not near:
        return None
    cy = int(y0 + h / 2.0)
    best = None
    for side, dy in ((x0, 1), (x0 + w - 1, -1)):
        for x in range(max(0, side - 3), min(W, side + 5)):
            if any(abs(x - o.src_stem[0]) <= 2 and ((dy > 0 and o.src_stem[2] > cy + il) or (dy < 0 and o.src_stem[1] < cy - il)) for o in near):
                continue
            y, miss = cy, 0
            last = cy
            while 0 <= y < H and miss <= 2:
                if gray[y, x] < 140:
                    last, miss = y, 0
                else:
                    miss += 1
                y += dy
            L = abs(last - cy)
            if L >= 2.2 * il and (best is None or L > best[0]):
                best = (L, x, last, dy)
    if best is None:
        return None
    _l, x, last, dy = best
    return (float(x), float(cy), float(last)) if dy > 0 else (float(x), float(last), float(cy))


def reread_with_rests(score, blobs, img_bgr, staff_groups, scale=1.0, _dbg=None):
    """[v9.50] 쉼표까지 빠져 박이 우연히 맞거나 틀린 마디(황금별 14·26마디: 16분쉼표가 빠지고 16분음표를 4분으로 늘려 4박을 맞춤).
    한 성부 보표의 빈 자리에서 또렷한 쉼표를 찾아 넣어 보고, 그 마디를 원본 꼬리·빔·점·셋잇단으로 다시 읽어 박이 정확히
    맞을 때만 받는다. 반환: 알림 문구 목록."""
    from score import editing as ed
    from score.model import Element
    gray = _gray(img_bgr, scale)
    good = ("ok", "anacrusis", "time_change")
    done = []
    if not getattr(score, "time_sig_known", True):
        return []
    for m in sorted(score.measures, key=lambda q: q.number):
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if getattr(m, "free_meter", False) or not bd or bd[1] > 1e8:
            continue
        for sn in range(1, len(grp) + 1):
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if not mine or any(not e.src_bbox for e in mine) or len({e.voice_no for e in mine}) != 1 \
                    or not any(e.kind == "note" for e in mine):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            if il < 8:
                continue
            left = bd[0]
            if m.first_in_system or m.number == 1:
                left = max(left, min(e.src_bbox[0] for e in mine) - 3.0 * il)
            fr = _gap_rests(gray, mine, ys, il, left, bd[1])
            if not fr or len(fr) > 4:
                continue
            st0 = (ed.validate(score).get(m.number) or ("ok",))[0]
            add = []
            for x, y, w, h, b in fr:
                el = Element(kind="rest", duration_base=b, dotted=False, src_bbox=(x, y, w, h), src_x=x, staff_no=sn,
                             voice_no=mine[0].voice_no)
                el.auto_added = True
                m.elements.append(el)
                add.append(el)
            r = reread_voices(score, blobs, img_bgr, staff_groups, scale, _dbg, only=(m.number, sn))
            st1 = (ed.validate(score).get(m.number) or ("",))[0]
            if r or (st0 not in good and st1 in good):
                done.append(f"{m.number}마디")
                continue
            m.elements[:] = [e for e in m.elements if not any(e is a for a in add)]
    return ["빠진 쉼표를 찾아 마디를 다시 읽었습니다: " + ", ".join(done)] if done else []


def reread_voices(score, blobs, img_bgr, staff_groups, scale=1.0, _dbg=None, only=None):
    """[v9.30] 마디 다시 읽기 — 화음·두 성부 보표와 '우연히 맞은' 마디까지. reread_measures는 화음 없는 한 성부에서
    머리가 남았거나 박이 틀린 마디만 봤다. 여기서는 보표마다 음을 성부별 '자리'(화음은 한 자리)로 나누고, 남은 머리는
    같은 기둥의 화음이나 기둥 방향이 같은 성부에 넣은 뒤, 자리마다 길이를 원본에서 다시 잰다. 성부의 합이 박자와 정확히
    맞고 지금 읽은 것과 다를 때만 바꾼다. 쉼표·온음표 길이는 읽은 값을 믿는다."""
    from . import brush
    from score import editing as ed
    gray = _gray(img_bgr, scale)
    H, W = gray.shape[:2]
    good = ("ok", "anacrusis", "time_change")
    if not getattr(score, "time_sig_known", True):
        return []
    # 빈 마디(놓친 마디선으로 새로 생김) 자리의 머리가 옆 마디 것으로 적혀 있으면 그 빈 마디로 옮긴다
    vacant = [m for m in score.measures if not m.elements and getattr(m, "_src_bounds", None) and m._src_bounds[1] < 1e8]
    by_no = {m.number: m for m in score.measures}
    for b in blobs or []:
        if vacant and b.get("kind") == "head" and b.get("measure") in by_no:
            cx_ = (b["box"][0] + b["box"][2]) / 2.0
            for v_ in vacant:
                if v_.system == by_no[b["measure"]].system and v_._src_bounds[0] < cx_ < v_._src_bounds[1]:
                    old = by_no[b["measure"]]
                    if old is not v_ and getattr(old, "unexplained_heads", None):
                        k_ = b.get("staff_no", 1)
                        old.unexplained_heads[k_] = max(0, old.unexplained_heads.get(k_, 0) - 1)
                        if not old.unexplained_heads[k_]:
                            old.unexplained_heads.pop(k_)
                    b["measure"] = v_.number
    # [v9.50] 머리가 마디선 너머 옆 마디 것으로 적혀 있으면 원본 마디선에 맞춰 옮긴다(하얀 겨울로 간다 37마디 첫 음)
    for b in blobs or []:
        o_ = by_no.get(b.get("measure")) if b.get("kind") == "head" else None
        bd_ = getattr(o_, "_src_bounds", None) if o_ is not None else None
        if not bd_ or bd_[1] > 1e8:
            continue
        cx_ = (b["box"][0] + b["box"][2]) / 2.0
        if bd_[0] <= cx_ <= bd_[1]:
            continue
        n_ = next((q for q in score.measures if q.system == o_.system and getattr(q, "_src_bounds", None)
                   and q._src_bounds[0] < cx_ < q._src_bounds[1]), None)
        if n_ is not None:
            k_ = b.get("staff_no", 1)
            uh_ = getattr(o_, "unexplained_heads", None)
            if uh_ and uh_.get(k_):
                uh_[k_] -= 1
                if not uh_[k_]:
                    uh_.pop(k_)
            b["measure"] = n_.number
    heads = {}
    for b in blobs or []:
        if b.get("kind") == "head" and b["box"][2] - b["box"][0] < 0.9 * (b.get("il") or 0) \
                and b["box"][3] - b["box"][1] < 0.75 * (b.get("il") or 0) and not b.get("hollow"):
            continue                                       # [v9.60] 꾸밈음 크기의 작은 머리
        if b.get("kind") == "head" and b.get("measure") is not None and (
                not b.get("small") or (b.get("hollow") and b["box"][2] - b["box"][0] >= 0.8 * (b.get("il") or 1e9))):   # 속 빈 머리는 꾸밈음이 아니다
            heads.setdefault((b["measure"], b.get("staff_no", 1)), []).append(b)
    out = []
    for m in sorted(score.measures, key=lambda q: q.number):
        if getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            if il < 8:
                continue
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if only is not None and only != (m.number, sn):
                continue
            hb = heads.get((m.number, sn), [])
            empty = not mine and bool(hb)                  # 놓친 마디선으로 새로 생긴 빈 마디
            if not empty and (not mine or any(not e.src_bbox for e in mine) or not any(e.kind == "note" for e in mine)):
                continue
            st0 = (ed.validate(score).get(m.number) or ("ok",))[0]
            saved_el = list(m.elements)
            saved = [(e, e.duration_base, e.dotted, e.double_dot, e.in_triplet, e.tup_actual, e.tup_normal,
                      e.voice_no, e.chord_group, getattr(e, "src_stem", None)) for e in m.elements]
            saved_uh = dict(getattr(m, "unexplained_heads", None) or {})

            def undo():
                m.elements[:] = saved_el
                for e, d, dt, dd, tr, ta, tn, v, cg, st_ in saved:
                    e.duration_base, e.dotted, e.double_dot, e.in_triplet = d, dt, dd, tr
                    e.tup_actual, e.tup_normal, e.voice_no, e.chord_group, e.src_stem = ta, tn, v, cg, st_
                m.unexplained_heads = saved_uh

            def is_up(e):
                st_ = getattr(e, "src_stem", None)
                if not st_:
                    return None
                return (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (st_[1] + st_[2]) / 2.0
            for e in mine:
                if e.kind == "note" and not getattr(e, "src_stem", None) and e.duration_base != 1:
                    e.src_stem = _find_stem(gray, e.src_bbox, il)
            voices, loosed = {}, []
            for e in mine:
                voices.setdefault(e.voice_no, []).append(e)
            if len(voices) > 2 and st0 not in good and all(is_up(e) is not None for e in mine if e.kind == "note" and e.duration_base != 1):
                # [v9.50] 한 보표에 성부가 셋 이상으로 흩어져 틀린 마디(10월의 어느 멋진 날에 25마디) — 기둥 방향으로 두 성부로 모은다
                # [v9.62] 위 성부 음과 화음으로 묶인 아래 성부 음(같은 마디 넷째 A4): 머리 왼쪽에서 아래로 뻗은 제 기둥이 있으면 푼다
                for e in [q for q in mine if q.kind == "note" and q.chord_group not in (-1, None) and is_up(q)]:
                    mem = [q for q in mine if q.chord_group == e.chord_group]
                    if len(mem) != 2 or e.src_bbox[1] < max(q.src_bbox[1] for q in mem):
                        continue
                    x_, y_, w_, h_ = e.src_bbox
                    best_ = None
                    for c in range(int(max(0, x_ - 0.2 * il)), int(x_ + 0.3 * il) + 1):
                        r = int(y_ + 0.75 * h_)
                        r0_ = r
                        while r < H and gray[r, c] < 140:
                            r += 1
                        if r - r0_ >= 2.0 * il and (best_ is None or r > best_[1]):
                            best_ = (c, r)
                    if best_ is None:
                        continue
                    for q in mem:
                        q.chord_group = -1
                    loosed.append(e)
                    e.src_stem = (float(best_[0]), float(y_ + h_ / 2.0), float(best_[1]))
                for e in mine:
                    if e.kind == "note" and is_up(e) is not None:
                        e.voice_no = 1 if is_up(e) else 2
                    elif e.voice_no not in (1, 2):
                        e.voice_no = 1 if e.src_bbox[1] + e.src_bbox[3] / 2.0 <= ys[2] else 2
                voices = {}
                for e in mine:
                    voices.setdefault(e.voice_no, []).append(e)
            if len(voices) > 2:
                undo()
                continue
            fail, added = False, []
            next_cg = max([getattr(e, "chord_group", -1) or -1 for e in m.elements] + [-1]) + 1
            for q in sorted(hb, key=lambda b: b["box"][0]):
                el = _new_note_at(score, q, m, sn, ys, il)
                if el is None or any(e.kind == "note" and abs(e.src_bbox[0] - el.src_bbox[0]) < 0.6 * il
                                     and abs(e.src_bbox[1] - el.src_bbox[1]) < 0.4 * il for e in mine):
                    fail = True
                    break
                el.src_stem = _find_stem(gray, el.src_bbox, il)
                if len(voices) == 2:
                    el.src_stem = _own_stem(gray, el, mine + added, il) or el.src_stem
                # 같은 기둥의 화음?
                mate = None
                for e in mine + [a_ for a_ in added]:
                    st_ = getattr(e, "src_stem", None)
                    if e.kind == "note" and st_ and el.src_stem and abs(st_[0] - el.src_stem[0]) <= 0.2 * il \
                            and min(st_[2], el.src_stem[2]) - max(st_[1], el.src_stem[1]) > 0.8 * il:
                        mate = e
                        break
                if mate is not None:
                    if mate.chord_group in (-1, None):
                        mate.chord_group = next_cg
                        next_cg += 1
                    el.chord_group, el.voice_no = mate.chord_group, mate.voice_no
                    el.src_stem = mate.src_stem
                elif el.src_stem is None:
                    fail = True
                    break
                elif empty:
                    el.voice_no = 1                        # 성부는 아래에서 기둥 방향으로 나눈다
                elif len(voices) == 1:
                    el.voice_no = next(iter(voices))
                else:
                    u = is_up(el)
                    best = None
                    for v, es in voices.items():
                        us = [is_up(e) for e in es if e.kind == "note" and is_up(e) is not None]
                        if us and sum(1 for x in us if x == u) * 2 > len(us):
                            best = v
                    if best is None:
                        fail = True
                        break
                    el.voice_no = best
                m.elements.append(el)
                voices.setdefault(el.voice_no, []).append(el)
                added.append(el)
            if fail:
                undo()
                continue
            if empty:
                ups = [e for e in added if is_up(e)]
                dns = [e for e in added if is_up(e) is False]
                clash = any(abs(a_.src_bbox[0] - b_.src_bbox[0]) < 0.8 * il for a_ in ups for b_ in dns)
                voices = {}
                for e in added:
                    e.voice_no = 2 if (clash and is_up(e) is False) else 1
                    voices.setdefault(e.voice_no, []).append(e)
            cap = ed._capacity_of(score, m)
            changed, all_ok = bool(added), True
            for v, es in voices.items():
                slots = {}
                for e in es:
                    cg = getattr(e, "chord_group", -1)
                    slots.setdefault(("c", cg) if e.kind == "note" and cg not in (-1, None) else id(e), []).append(e)
                seq = sorted(slots.values(), key=lambda g: min(e.src_bbox[0] for e in g))
                xs = [min(e.src_bbox[0] for e in g) for g in seq]
                if any(b_ - a_ < 0.8 * il for a_, b_ in zip(xs, xs[1:])):
                    all_ok = False
                    break
                lens = []
                # [v9.50] 두 성부의 머리가 나란히 붙으면(2도·3도) 옆 머리를 꼬리로 세거나 점이 옆 머리 뒤에 숨는다
                # (그대 있는 곳까지 23마디) — 상대 성부의 머리를 지운 그림에서 재고, 점은 두 머리 오른쪽에서 함께 센다
                gm, close = gray, {}
                if len(voices) == 2:
                    oth = [e for v2, es2 in voices.items() if v2 != v for e in es2 if e.kind == "note" and e.src_bbox]
                    for e in es:
                        if e.kind != "note" or not e.src_bbox:
                            continue
                        for o in oth:
                            gap_ = max(o.src_bbox[0], e.src_bbox[0]) - min(o.src_bbox[0] + o.src_bbox[2], e.src_bbox[0] + e.src_bbox[2])
                            if gap_ < 0.45 * il and abs(o.src_bbox[1] - e.src_bbox[1]) < 1.7 * il:
                                close[id(e)] = o
                    if close:
                        gm = gray.copy()
                        for e in es:
                            o = close.get(id(e))
                            if o is None:
                                continue
                            ox, oy, ow, oh = [int(t) for t in o.src_bbox]
                            sx_ = e.src_stem[0] if getattr(e, "src_stem", None) else None
                            for c in range(max(0, ox - 1), min(W, ox + ow + 2)):
                                if (sx_ is None or abs(c - sx_) > 0.12 * il) and not (e.src_bbox[0] <= c < e.src_bbox[0] + e.src_bbox[2]
                                                                                     and abs(oy - e.src_bbox[1]) < 0.9 * il):
                                    gm[max(0, oy - 1):oy + oh + 2, c] = 255

                def pair_dots(e):
                    """붙은 두 머리 오른쪽의 점 — 높이가 다른 점이 둘이면 두 음 모두 점음표"""
                    o = close[id(e)]
                    xr_ = min(e.src_bbox[0] + e.src_bbox[2], o.src_bbox[0] + o.src_bbox[2])
                    xm_ = max(e.src_bbox[0] + e.src_bbox[2], o.src_bbox[0] + o.src_bbox[2])
                    y0_ = int(max(0, min(e.src_bbox[1], o.src_bbox[1]) - 0.6 * il))
                    y1_ = int(min(H, max(e.src_bbox[1] + e.src_bbox[3], o.src_bbox[1] + o.src_bbox[3]) + 0.8 * il))
                    x0_ = int(xr_ + 0.05 * il)
                    rg = (gray[y0_:y1_, x0_:int(min(W, xm_ + 1.3 * il))] < 140).astype(np.uint8)
                    if rg.size == 0:
                        return 0
                    for q_ in (e, o):                      # 두 머리와 기둥을 지운다
                        hx_, hy_, hw_, hh_ = [int(t) for t in q_.src_bbox]
                        rg[max(0, hy_ - y0_ - 1):max(0, hy_ + hh_ - y0_ + 2), max(0, hx_ - x0_ - 1):max(0, hx_ + hw_ - x0_ + 2)] = 0
                        if getattr(q_, "src_stem", None):
                            c_ = int(round(q_.src_stem[0])) - x0_
                            if c_ + 3 > 0:
                                rg[:, max(0, c_ - 3):c_ + 4] = 0
                    for ly in ys:                          # 오선 걷기
                        r_0, r_1 = int(round(ly - y0_)) - max(1, int(0.08 * il)), int(round(ly - y0_)) + max(1, int(0.08 * il))
                        if 0 < r_0 and r_1 < rg.shape[0] - 1:
                            c_ = (rg[r_0 - 1] == 0) & (rg[r_1 + 1] == 0)
                            rg[r_0:r_1 + 1, c_] = 0
                    nd, _ld, sd, _cd = _ccs(rg, 8)
                    ds = [sd[j] for j in range(1, nd) if 0.22 * il <= sd[j][2] <= 0.62 * il and 0.22 * il <= sd[j][3] <= 0.62 * il
                          and abs(int(sd[j][2]) - int(sd[j][3])) <= 0.18 * il and sd[j][4] >= 0.6 * sd[j][2] * sd[j][3]]
                    return 1 if len(ds) == 2 and abs(int(ds[0][0]) - int(ds[1][0])) < 1.6 * il \
                        and abs(int(ds[0][1]) - int(ds[1][1])) > 0.5 * il else 0
                for g in seq:
                    e0 = g[0]
                    if e0.kind != "note" or e0.duration_base == 1:
                        lens.append((e0.duration_base, 2 if e0.double_dot else 1 if e0.dotted else 0))
                        continue
                    with_st = [e for e in g if getattr(e, "src_stem", None)]
                    if not with_st:
                        lens = None
                        break
                    u = is_up(with_st[0])
                    # 기둥 끝에서 먼 음에서 잰다(화음 머리가 꼬리 창에 걸리지 않게)
                    far = (max if u else min)(with_st, key=lambda e: e.src_bbox[1])
                    if id(far) in close and e0.duration_base in (1, 2) and len(g) == 1:
                        # 옆 머리에 가려 속이 빈 것으로 읽힌 검은 머리 — 가운데가 까맣면 4분부터 다시 잰다
                        bx_, by_, bw_, bh_ = [int(t) for t in far.src_bbox]
                        core = gray[by_ + int(0.35 * bh_):by_ + int(0.65 * bh_) + 1, bx_ + int(0.35 * bw_):bx_ + int(0.65 * bw_) + 1]
                        if core.size and (core < 140).mean() > 0.95:
                            e0.duration_base = 4
                    r_ = _ink_len(gm, far, il)
                    if r_ and r_[0] and r_[0] > e0.duration_base and (e0 not in added or id(far) in close) \
                            and not _beam_at_stem(gm, far, il) and not _flag_touches(gm, far, il):
                        r_ = (e0.duration_base, r_[1])      # 꼬리로 센 잉크가 기둥에 붙어 있지 않다(글자)
                    if r_ is None or r_[0] is None:
                        lens = None
                        break
                    dots = max((_ink_len(gm, e, il) or (0, 0))[1] for e in with_st)
                    if any(id(e) in close for e in with_st):
                        dots = max(pair_dots(e) for e in with_st if id(e) in close)
                    lens.append((r_[0], min(dots, 2)))
                if lens is None:
                    all_ok = False
                    break
                if all(len(g) == 1 for g in seq):          # [v9.43] 코드 글자에 가린 빔(성가 303번 6마디)
                    pl_ = _paired_lengths(gray, [g[0] for g in seq], il)
                    lens = [(8, t[1]) if pl_.get(id(g[0])) == 8 and t[0] in (4, 16) else
                            (16, t[1]) if close and pl_.get(id(g[0])) == 16 and t[0] == 8 else t for g, t in zip(seq, lens)]

                def total():
                    return sum(g[0].quarter_length() for g in seq)
                before = total()
                trip0 = [e.in_triplet for g in seq for e in g]
                for g, (d, dt) in zip(seq, lens):
                    for e in g:
                        e.duration_base, e.dotted, e.double_dot = d, dt >= 1, dt == 2
                if abs(total() - cap) > 1e-6 and not any(trip0) and total() > cap:
                    for i_ in range(len(seq) - 2):
                        run = seq[i_:i_ + 3]
                        if len({(g[0].duration_base, g[0].dotted) for g in run}) != 1 or run[0][0].dotted \
                                or abs(total() - cap - run[0][0].quarter_length()) > 1e-6:
                            continue
                        xa = int(max(0, min(e.src_bbox[0] for e in run[0]) - 0.3 * il))
                        xb = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in run[-1]) + 0.8 * il))
                        for ya, yb in ((ys[0] - 4.5 * il, ys[0] - 0.1 * il), (ys[4] + 0.1 * il, ys[4] + 4.5 * il)):
                            ya, yb = int(max(0, ya)), int(min(H, yb))
                            tp = brush.find_tuplet3(gray[ya:yb, xa:xb] < 140, il) if yb - ya > il else None
                            if tp and tp[0] >= 0.85 and abs(tp[1] - (xb - xa) / 2.0) <= 0.2 * (xb - xa):
                                for g in run:
                                    for e in g:
                                        e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
                                break
                        if abs(total() - cap) < 1e-6:
                            break
                if abs(total() - cap) > 1e-6:
                    if _dbg is not None:
                        _dbg.append((m.number, sn, v, st0, "합", round(before, 3), round(total(), 3), cap, len(added), lens))
                    all_ok = False
                    break
            now = {id(e): (e.duration_base, e.dotted, e.double_dot, e.in_triplet) for e in m.elements}
            diff = [q for q in saved if now.get(id(q[0])) != (q[1], q[2], q[3], q[4])]
            # [v9.62] 틀린 마디는 길이가 그대로여도 성부만 바로잡아 맞으면 받는다(10월의 어느 멋진 날에 25마디)
            changed = changed or bool(diff) or (st0 not in good and any(q[0].voice_no != q[7] or q[0].chord_group != q[8] for q in saved))
            if not all_ok or not changed or (ed.validate(score).get(m.number) or ("",))[0] not in good:
                undo()
                continue
            if _dbg is not None:
                _dbg.append((m.number, sn, "고침", st0, len(added), [(q[0].step, q[1], q[2], "→", now[id(q[0])][:2]) for q in diff]))
            for el in added:
                el.auto_added = True
            for el in loosed:
                if not _beam_at_stem(gray, el, il):
                    el.beam_group = -1
            for q in hb:
                q["kind"] = "done"
            if hb:
                (m.unexplained_heads or {}).pop(sn, None)
                score.suggestions = [q for q in (score.suggestions or []) if q.get("measure") != m.number
                                     or getattr(q.get("element"), "staff_no", 1) != sn]
            if m.number not in out:
                out.append(m.number)
    return ["원본의 꼬리·빔·점을 다시 재어 음 길이·빠진 음을 바로잡았습니다: "
            + ", ".join(str(n) for n in out) + "마디"] if out else []


def refit_after_accept(score, m, gray, staff_groups):
    """[v7.00] 제안 음표를 넣었더니 마디가 넘칠 때: 그 마디의 빔 없는 4분·8분음표 꼬리를 원본 잉크로 다시 세어
    (4분 → 8분·16분, 8분 → 16분) 마디가 정확히 맞으면 고친다. 고친 음 수를 돌려준다."""
    from score import editing as ed
    good = ("ok", "anacrusis", "time_change")
    if (ed.validate(score).get(m.number) or ("",))[0] != "over":
        return 0
    grp = (staff_groups or {}).get(m.system) or []
    cand = []
    for e in m.elements:
        if e.kind != "note" or e.is_grace or e.duration_base not in (4, 8) or e.dotted or not e.src_bbox \
                or e.staff_no - 1 >= len(grp) or getattr(e, "chord_group", -1) not in (-1, None) \
                or (e.beam_group is not None and e.beam_group >= 0) or not getattr(e, "src_stem", None):
            continue
        ys = grp[e.staff_no - 1]
        il = (ys[4] - ys[0]) / 4.0
        try:
            fl = _flag_base(gray, e, il)                  # [v7.13] 32분까지
        except Exception:
            continue
        if fl in (8, 16, 32) and fl > e.duration_base:
            cand.append((e, fl))
    if not cand:
        return 0
    saved = [(e, e.duration_base) for e, _b in cand]
    for e, b in cand:
        e.duration_base = b
    if (ed.validate(score).get(m.number) or ("",))[0] in good:
        return len(cand)
    for e, b in saved:
        e.duration_base = b
    return 0


def drop_fermatas_in_lyrics(score, omr_path, sheet, bands):
    """[v7.00] 가사 줄 안의 '아래 늘임표'는 가사 글자를 잘못 읽은 것이다(노래로 배우는 음악사 102마디: 가사 '의'를
    FERMATA_BELOW 0.61로 읽음 — 진짜 늘임표도 0.5~0.9라 신뢰도로는 가를 수 없다). 그 늘임표가 붙은 음에서 뗀다."""
    if not omr_path or not bands:
        return []
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return []
    out = []
    for el in root.iter():
        if el.get("shape") != "FERMATA_BELOW":
            continue
        b = el.find("bounds")
        if b is None:
            continue
        fx = float(b.get("x")) + float(b.get("w")) / 2.0
        fy = float(b.get("y")) + float(b.get("h")) / 2.0
        if not any(x0 <= fx <= x1 and y0 <= fy <= y1 for x0, y0, x1, y1 in bands):
            continue
        best = None
        for m in score.measures:
            for e in m.elements:
                if getattr(e, "ferm_src", None) and e.ferm_src[2]:
                    continue                               # [v9.71] 오선 위에서 원본 잉크로 확인한 늘임표(성가 526번 13마디)
                if getattr(e, "fermata", False) and e.src_bbox and e.src_bbox[1] < fy:
                    d = abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - fx)
                    if d <= 1.5 * e.src_bbox[2] and fy - e.src_bbox[1] <= 12 * e.src_bbox[3] \
                            and (best is None or d < best[0]):
                        best = (d, m, e)
        if best is not None:
            _d, m, e = best
            for q in m.elements:                       # 같은 화음의 음도
                if q is e or (e.chord_group not in (-1, None) and q.chord_group == e.chord_group
                              and q.voice_no == e.voice_no and q.staff_no == e.staff_no):
                    q.fermata = False
            out.append(m.number)
    return [f"가사 글자를 잘못 읽은 늘임표를 뺐습니다: {', '.join(str(n) for n in out)}마디"] if out else []


def drop_tuplets_in_lyrics(score, omr_path, sheet, bands):
    """[v7.32] 가사 줄 안의 셋잇단 숫자 '3'은 가사 글자를 잘못 읽은 것(성가 111번 9마디: 가사 '서' 자리를
    TUPLET_THREE 0.76으로 읽어 8분 셋이 셋잇단이 됨 → 마디 0.5박 부족). 그 숫자 가까이의 셋잇단을 풀어 마디가
    맞으면 둔다. 반환: 알림 줄 목록."""
    from score import editing as ed
    if not omr_path or not bands:
        return []
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return []
    good = ("ok", "anacrusis", "time_change")
    out = []
    for t in root.iter("tuplet"):
        b = t.find("bounds")
        if b is None:
            continue
        x, y, w, h = (float(b.get(k)) for k in ("x", "y", "w", "h"))
        cx, cy = x + w / 2.0, y + h / 2.0
        if not any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in bands):
            continue
        for m in score.measures:
            near = [e for e in m.elements if e.in_triplet and e.src_bbox
                    and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 3.0 * max(w, 20)]
            if not near:
                continue
            if ed.validate(score).get(m.number, ("",))[0] in good:
                continue
            grp = [e for e in m.elements if e.in_triplet]
            saved = [(e, e.in_triplet, e.tup_actual, e.tup_normal) for e in grp]
            for e in grp:
                e.in_triplet, e.tup_actual, e.tup_normal = False, 3, 2
            if ed.validate(score).get(m.number, ("",))[0] in good:
                out.append(m.number)
            else:
                for e, a, ta, tn in saved:
                    e.in_triplet, e.tup_actual, e.tup_normal = a, ta, tn
    return [f"가사 글자를 셋잇단 숫자로 잘못 읽은 것을 풀었습니다: {', '.join(map(str, out))}마디"] if out else []


def drop_articulations_in_lyrics(score, bands):
    """[v7.21] 가사 줄 안에 놓인 '아래' 악센트·스타카토·테누토·마르카토는 가사 글자 획을 잘못 읽은 것이다(성가 469번
    12마디: 덧줄 두 개 아래 A3 밑 '사' 글자를 ACCENT로 읽음 — 머리에서 1.9칸이라 v6.83의 '오선 아래 머리 바로 밑' 예외에
    걸려 남았다). 기호 가운데가 그림에서 찾은 가사 줄 안이면 뗀다."""
    if not bands:
        return []
    out = []
    for m in score.measures:
        for e in m.elements:
            arts = getattr(e, "articulations", None) or []
            if not arts or not e.src_bbox:
                continue
            hx = e.src_bbox[0] + e.src_bbox[2] / 2.0
            hy = e.src_bbox[1] + e.src_bbox[3] / 2.0
            keep = []
            for a in arts:
                if isinstance(a, dict) and not a.get("above", True) and "dx" in a and "dy" in a \
                        and a.get("kind") in ("accent", "staccato", "tenuto", "marcato", "staccatissimo"):
                    ax, ay = hx + float(a["dx"]), hy + float(a["dy"])
                    if any(x0 <= ax <= x1 and y0 <= ay <= y1 for x0, y0, x1, y1 in bands):
                        continue
                keep.append(a)
            if len(keep) != len(arts):
                e.articulations = keep
                if m.number not in out:
                    out.append(m.number)
    return [f"가사 글자를 잘못 읽은 악센트·스타카토 등을 뺐습니다: {', '.join(str(n) for n in out)}마디"] if out else []


def recover_offstaff_whole_rests(score, gray, staff_groups):
    """[v7.00] 두 성부 마디에서 오선 밖(위·아래)에 그려진 온쉼표(다른 성부가 한 마디 쉬는 표시)를 넣는다 — Audiveris는
    오선 밖의 검은 네모를 쉼표로 읽지 않는다(노래로 배우는 음악사 40마디: 아래 성부 마름모 8분음표 8개, 위 성부
    온쉼표). 마디가 맞고 그 보표에 성부가 하나뿐일 때, 오선에서 0.6~3.5칸 떨어진 곳에 폭 1.0~1.8칸·높이
    0.38~0.7칸의 꽉 찬 네모가 혼자 있으면 온쉼표로 본다. 넣은 뒤에도 마디가 맞아야 남긴다."""
    from score import editing as ed
    from score.model import Element
    H, W = gray.shape[:2]
    good = ("ok", "anacrusis", "time_change")
    out = []
    st_all = ed.validate(score)
    for m in score.measures:
        bd = getattr(m, "_src_bounds", None)
        if not bd or bd[1] >= 10 ** 8 or (st_all.get(m.number) or ("",))[0] not in good \
                or getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        for sn in sorted({e.staff_no for e in m.elements}):
            es = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if sn - 1 >= len(grp) or len({e.voice_no for e in es}) != 1 or len(es) < 2 \
                    or not any(e.kind == "note" for e in es):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            xa, xb = int(max(0, bd[0] + 0.5 * il)), int(min(W, bd[1] - 0.5 * il))
            if xb - xa < 3 * il:
                continue
            found, cands_ = None, []
            for ya, yb in ((int(ys[0] - 3.5 * il), int(ys[0] - 0.2 * il)), (int(ys[4] + 0.2 * il), int(ys[4] + 3.5 * il))):
                ya, yb = max(0, ya), min(H, yb)
                if yb - ya < il:
                    continue
                reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                n, _lab, stt, _c = _ccs(reg, 8)
                for j in range(1, n):
                    bx, by, bw, bh, ar = (int(v) for v in stt[j])
                    if not (1.0 * il <= bw <= 1.8 * il and 0.38 * il <= bh <= 0.7 * il and ar >= 0.82 * bw * bh):
                        continue
                    if by <= 1 or by + bh >= reg.shape[0] - 1:
                        continue
                    # 둘레 0.5칸에 다른 잉크가 없어야 한다(빔·글자 조각이 아님)
                    p_ = int(0.5 * il)
                    X0, X1 = max(0, bx - p_), min(reg.shape[1], bx + bw + p_)
                    Y0, Y1 = max(0, by - p_), min(reg.shape[0], by + bh + p_)
                    if int(reg[Y0:Y1, X0:X1].sum()) > ar + 0.08 * il * il:
                        continue
                    gx0, gy0 = xa + bx, ya + by
                    if any(e.src_bbox and e.src_bbox[0] - 0.3 * il < gx0 + bw and e.src_bbox[0] + e.src_bbox[2] + 0.3 * il > gx0
                           and e.src_bbox[1] - 0.3 * il < gy0 + bh and e.src_bbox[1] + e.src_bbox[3] + 0.3 * il > gy0
                           for e in es):
                        continue
                    cands_.append((gx0, gy0, bw, bh, ya < ys[0]))
            # 네모가 꼭 하나일 때만(위·아래에 여럿이면 두 성부가 번갈아 쉬는 2분쉼표들 — 옹헤야)
            found = cands_[0] if len(cands_) == 1 else None
            # 온마디 쉼표는 마디 가운데에 찍힌다 — 가운데에서 마디 폭의 0.15 넘게 벗어나면 다른 것(2분쉼표 등)
            if found and abs(found[0] + found[2] / 2.0 - (bd[0] + bd[1]) / 2.0) > 0.15 * (bd[1] - bd[0]):
                found = None
            if not found:
                continue
            gx0, gy0, bw, bh, above = found
            v0 = es[0].voice_no
            el = Element(kind="rest", duration_base=1, dotted=False)
            el.staff_no = sn
            el.voice_no = (v0 - 1 if v0 > 1 else v0 + 1) if above else v0 + 1
            if above and v0 == 1:                     # 위 성부가 1번이 되게 번호를 바꾼다
                for e in es:
                    e.voice_no = 2
                el.voice_no = 1
            el.src_bbox = (gx0, gy0, bw, bh)
            el.src_x = gx0
            el.auto_added = True
            m.elements.insert(0, el)
            if (ed.validate(score).get(m.number) or ("",))[0] in good:
                out.append(m.number)
            else:
                m.elements.remove(el)
                if above and v0 == 1:
                    for e in es:
                        e.voice_no = 1
    return [f"오선 밖에 그려진 다른 성부의 온쉼표를 넣었습니다: {', '.join(str(n) for n in out)}마디"] if out else []


def recover_accents(score, gray, staff_groups, _dbg=None):
    """[v7.00] Audiveris가 놓친 악센트(>)를 원본에서 찾는다(노래로 배우는 음악사 41마디: 나란한 악센트 둘 중 하나만
    읽음). 음표 위(기둥이 위면 기둥 끝 위, 아래면 머리 위) 0.2~2.4칸의 좁은 창에서 폭 1.0~1.9칸·높이 0.55~1.3칸의
    혼자 떨어진 잉크 덩어리가 글꼴 악센트 모양과 맞으면(겹침 0.85 이상 — 진짜는 0.99, 꼬리·머리 조각은 0.7 이하) 그 음에 붙인다."""
    from . import brush
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        taken = []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            if any(a.get("kind") in ("accent", "marcato") for a in (e.articulations or []) if isinstance(a, dict)):
                continue
            if getattr(e, "chord_group", -1) not in (-1, None) and any(
                    q is not e and q.chord_group == e.chord_group and q.staff_no == e.staff_no and q.src_bbox
                    and q.src_bbox[1] < e.src_bbox[1] for q in m.elements):
                continue                                   # 화음은 맨 위 음에서만 본다
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            x, y, w, h = e.src_bbox
            top = y
            st_ = getattr(e, "src_stem", None)
            if st_ and st_[1] < y:
                top = st_[1]
            cx = x + w / 2.0
            xa, xb = int(cx - 1.6 * il), int(cx + 2.0 * il)
            ya, yb = int(top - 2.6 * il), int(top + 0.25 * il)
            xa, xb, ya, yb = max(0, xa), min(W, xb), max(0, ya), min(H - 1, yb)
            if xb - xa < il or yb - ya < il:
                continue
            reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            # 오선 줄(창을 가로지르는 얇은 줄)은 걷는다
            rows = reg.mean(axis=1) > 0.9
            reg[rows, :] = 0
            n, lab, stt, _c = _ccs(reg, 8)
            for j in range(1, n):
                bx, by, bw, bh, ar = (int(v) for v in stt[j])
                if not (1.0 * il <= bw <= 1.9 * il and 0.55 * il <= bh <= 1.3 * il):
                    continue
                if bx <= 0 or by <= 0 or bx + bw >= reg.shape[1]:
                    continue
                if by + bh >= reg.shape[0]:               # 창 바닥에 닿음 — 아래로 이어지는 잉크(기둥·머리)면 버린다
                    last = lab[reg.shape[0] - 1, bx:bx + bw] == j
                    below = gray[yb, xa + bx:xa + bx + bw] < 140
                    if (last & below).any():
                        continue
                gcx = xa + bx + bw / 2.0
                if abs(gcx - cx) > 1.0 * il:
                    continue
                if ar > 0.45 * bw * bh:
                    continue                               # 꽉 찬 덩어리(머리·쉼표)는 아니다
                ink = (lab[by:by + bh, bx:bx + bw] == j)
                best = 0.0
                for f in (0.8, 0.9, 1.0, 1.1, 1.25, 1.4):
                    t = brush._template("\uE4A0", 4 * il * f)
                    if t is None or not (0.7 <= t.shape[1] / max(1, bw) <= 1.4 and 0.6 <= t.shape[0] / max(1, bh) <= 1.6):
                        continue
                    best = max(best, brush._iou_centered(ink, t))
                if _dbg is not None:
                    _dbg.append((m.number, int(gcx), ya + by, bw, bh, round(best, 2)))
                gb = (xa + bx, ya + by)
                if best < 0.85 or any(abs(gb[0] - tx) < 4 and abs(gb[1] - ty) < 4 for tx, ty in taken):
                    continue
                taken.append(gb)
                e.articulations = list(e.articulations or []) + [
                    {"kind": "accent", "above": True, "dx": gcx - cx, "dy": (ya + by + bh / 2.0) - (y + h / 2.0)}]
                out.append(m.number)
                break
    return [f"원본에서 찾은 악센트(>) {len(out)}개를 넣었습니다: " + ", ".join(str(n) for n in sorted(set(out))[:10]) + "마디"] if out else []


def drop_slurs_in_lyrics(score, omr_path, staff_groups, sheet, bands):
    """[v7.00] 가사 줄 안의 '이음줄'은 가사 글자의 획을 잘못 읽은 것이다(Sorry Sorry 둘째 줄: 두 줄 가사 아래에
    작은 호 여럿). 이음줄 자리에 걸친 Audiveris 이음줄이 모두 가사 줄 안에 있으면 지운다. 지운 개수."""
    if not omr_path or not bands:
        return 0
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return 0
    inters = []
    for el in root.iter("slur"):
        b = el.find("bounds")
        if b is not None:
            inters.append((float(b.get("x")), float(b.get("y")), float(b.get("w")), float(b.get("h"))))
    n = 0
    for a in list(score.arcs):
        s, e = a.start, a.stop
        if a.kind != "slur" or getattr(a, "auto_added", False) or not s.src_bbox or not e.src_bbox:
            continue
        m = next((m_ for m_ in score.measures if s in m_.elements), None)
        grp = (staff_groups or {}).get(m.system) if m else None
        if not grp or s.staff_no - 1 >= len(grp):
            continue
        ys = grp[s.staff_no - 1]
        il = (ys[4] - ys[0]) / 4.0
        x0 = min(s.src_bbox[0], e.src_bbox[0]) - 0.5 * il
        x1 = max(s.src_bbox[0] + s.src_bbox[2], e.src_bbox[0] + e.src_bbox[2]) + 0.5 * il
        y0, y1 = ys[0] - 5 * il, ys[4] + 9 * il
        near = [it for it in inters if it[0] < x1 and it[0] + it[2] > x0 and y0 <= it[1] + it[3] / 2.0 <= y1]
        if not near and not getattr(a, "src_curve", None):
            continue
        def _in_band(it):
            cx, cy = it[0] + it[2] / 2.0, it[1] + it[3] / 2.0
            return any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in bands)
        cv_ = getattr(a, "src_curve", None)
        by_curve = False
        if cv_ and len(cv_) >= 4:                     # 원본 곡선 자리가 적혀 있으면 그 가운데로 본다
            pts = list(zip(cv_[0::2], cv_[1::2]))
            mx_, my_ = sum(p_[0] for p_ in pts) / len(pts), sum(p_[1] for p_ in pts) / len(pts)
            by_curve = any(bx0 <= mx_ <= bx1 and by0 <= my_ <= by1 for bx0, by0, bx1, by1 in bands)
        # 진짜 이음줄은 음표(머리·기둥 끝)에 붙어 있다 — 두 음의 아래 끝에서 1.5칸 넘게 떨어진 것만 가사 획으로 본다
        # (사냥꾼의 합창: 빔 아래의 진짜 이음줄이 가사 줄 상자에 걸쳐 지워졌다)
        def _bot(q):
            st_ = getattr(q, "src_stem", None)
            return max(q.src_bbox[1] + q.src_bbox[3], st_[2] if st_ else 0)
        ext = max(_bot(s), _bot(e))
        if by_curve:
            far = min(cv_[1::2]) - ext >= 1.5 * il
        else:
            far = bool(near) and min(it[1] for it in near) - ext >= 1.5 * il
        if far and (by_curve or (near and all(_in_band(it) for it in near))):
            score.arcs.remove(a)
            s.slur_start = False
            e.slur_stop = False
            n += 1
    return n


def drop_slurs_on_flags(score, staff_groups):
    """[v7.42] 음표 꼬리 곡선을 이음줄로 읽은 것을 지운다.
    - 쾌지나칭칭나네 1마디: 빔 없는 16분 두 개의 겹꼬리(위 기둥) → 첫 음에서 셋째 음으로 가는 이음줄
    - [v7.43] 뭉게구름 14마디: 아래 기둥 점8분 F의 꼬리 → 앞 음 A3에서 F로 오는 이음줄(그래서 F가 점4분이 됨)
    두 끝 음 중 하나의 꼬리 자리(기둥 바깥쪽 1.6칸 안, 머리 끝 ~ 기둥 끝 사이)에 곡선 전체가 들어 있고 4칸보다 짧으면
    꼬리다. 진짜 이음줄은 머리 위·아래를 지나 기둥 끝 바깥으로 나간다."""
    n = 0
    for a in list(score.arcs):
        s, e = a.start, a.stop
        cv_ = getattr(a, "src_curve", None)
        if a.kind != "slur" or getattr(a, "auto_added", False) or not cv_ or len(cv_) < 8:
            continue
        if isinstance(cv_[0], (tuple, list)):
            continue
        m = next((m_ for m_ in score.measures if s in m_.elements), None)
        grp = (staff_groups or {}).get(m.system) if m else None
        if not grp or s.staff_no - 1 >= len(grp):
            continue
        ys = grp[s.staff_no - 1]
        il = (ys[4] - ys[0]) / 4.0
        xs, yv = list(cv_[0::2]), list(cv_[1::2])
        if max(xs) - min(xs) >= 4.0 * il:
            continue
        hit = False
        for q in (s, e):
            if q.kind != "note" or q.is_grace or not q.src_bbox or getattr(q, "beam_group", -1) != -1:
                continue
            hx, hy, hw, hh = q.src_bbox
            stem = getattr(q, "src_stem", None)
            up = None
            if stem:
                if stem[1] < hy - 0.8 * il and stem[2] <= hy + hh + 0.5 * il:
                    up = True
                elif stem[2] > hy + hh + 0.8 * il and stem[1] >= hy - 0.5 * il:
                    up = False
            elif q is s and q.duration_base >= 8:
                up = True                       # 기둥을 모르면 예전 규칙(위 기둥 시작 음)만
            if up is None:
                continue
            sx_ = stem[0] if stem else hx + hw
            if up:
                top = (stem[1] if stem else hy - 3.5 * il) - 0.3 * il
                inside = (sx_ - 0.4 * il <= min(xs) and max(xs) <= sx_ + 1.6 * il
                          and min(yv) >= top and max(yv) <= hy + 0.2 * hh)
            else:
                bot = stem[2] + 0.3 * il
                inside = (sx_ - 0.4 * il <= min(xs) and max(xs) <= sx_ + 1.6 * il
                          and min(yv) >= hy + 0.8 * hh and max(yv) <= bot)
            if inside:
                hit = True
                break
        if hit:
            score.arcs.remove(a)
            s.slur_start = False
            e.slur_stop = False
            n += 1
    return n


def fix_multivoice_flags(score, gray, staff_groups):
    """[v7.43] 두 성부 마디의 음표 길이를 꼬리 수로 바로잡는다(길이 고치기 fix_durations_by_ink는 한 성부 마디만 본다).
    빔 없는 채운 머리 음의 기둥 끝 꼬리 수(_flag_base)가 지금 길이와 다르면 바꿔 보고, 그 성부의 박 합이 마디 길이와
    딱 맞을 때만 둔다(뭉게구름 14마디: 꼬리를 이음줄로 읽어 점8분 F·A가 점4분이 됨). 반환: 고친 마디 번호들."""
    from score import editing as ed
    fixed = []
    for m in score.measures:
        if getattr(m, "source_as_is", False):
            continue
        grp = (staff_groups or {}).get(m.system)
        if not grp:
            continue
        cap = ed._capacity_of(score, m)
        for sn in range(1, len(grp) + 1):
            voices = sorted({e.voice_no for e in m.elements if e.staff_no == sn and not e.is_grace})
            if len(voices) < 2:
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            for vo in voices:
                sums = m.quarter_sum_by_voice(cap)
                if abs(sums.get((sn, vo), 0.0) - cap) < 1e-3:
                    continue
                cands = []
                for e in m.elements:
                    if e.staff_no != sn or e.voice_no != vo or e.kind != "note" or e.is_grace \
                            or e.duration_base < 4 or getattr(e, "beam_group", -1) != -1 \
                            or getattr(e, "in_triplet", False) or not getattr(e, "src_stem", None):
                        continue
                    fb = _flag_base(gray, e, il)
                    if fb and fb != e.duration_base:
                        cands.append((e, fb))
                if not cands or len(cands) > 4:
                    continue
                import itertools
                done = False
                for k in range(1, len(cands) + 1):
                    for combo in itertools.combinations(cands, k):
                        old = [(e, e.duration_base) for e, _fb in combo]
                        for e, fb in combo:
                            e.duration_base = fb
                        if abs(m.quarter_sum_by_voice(cap).get((sn, vo), 0.0) - cap) < 1e-3:
                            done = True
                            break
                        for e, b0 in old:
                            e.duration_base = b0
                    if done:
                        break
                if done:
                    fixed.append(m.number)
    return sorted(set(fixed))


def _ink_dot_right(gray, box, il):
    """머리 상자 바로 오른쪽(0.1~1.0칸)에 붙임점 크기의 잉크 덩어리가 있는가."""
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = gray.shape[:2]
    # 꼬리 달린 위 기둥 음은 점이 꼬리 오른쪽(머리에서 1.2칸쯤)에, 줄 위 음은 위 칸에 찍힌다
    ax, bx = max(0, int(x1 + 0.08 * il)), min(W, int(x1 + 1.7 * il))
    ay, by = max(0, int(y0 - 0.6 * il)), min(H, int(y1 + 0.3 * il))
    if bx - ax < 3 or by - ay < 3:
        return False
    msk = (gray[ay:by, ax:bx] < 140).astype(np.uint8)
    msk[msk.mean(axis=1) > 0.8, :] = 0                 # 오선
    n, _lab, st, _c = cv2.connectedComponentsWithStats(msk, 8)
    for k in range(1, n):
        cx_, cy_, w_, h_, a_ = st[k]
        if 0.18 * il <= w_ <= 0.55 * il and 0.18 * il <= h_ <= 0.55 * il and a_ >= 0.55 * w_ * h_ \
                and cx_ > 0 and cx_ + w_ < msk.shape[1] and cy_ > 0 and cy_ + h_ < msk.shape[0]:
            return True
    return False


def recover_multivoice_heads(score, blobs, gray, staff_groups):
    """[v7.43] 두 성부 마디에서 Audiveris가 머리로는 읽었지만 성부에 넣지 못해 버린 음을 되살린다
    (recover_dropped_notes는 한 성부 마디만 본다). 머리의 기둥 방향(위·아래)이 같은 성부에 넣고, 꼬리 수로 길이를 정해
    그 성부가 마디 길이를 정확히 채울 때만 넣는다(뭉게구름 14마디 끝: 위 성부 A8, 아래 성부 A♮8).
    [v7.51] 성부가 셋 이상으로 쪼개졌거나 뒤섞인 마디는 먼저 기둥 방향으로 다시 나눈다(위 기둥 = 1성부, 아래 기둥 =
    2성부 — 뭉게구름 5·16마디). 넣는 머리의 붙임점도 잉크로 본다. 마디가 맞게 될 때만 바꾸고, 아니면 모두 되돌린다.
    반환: 고친 마디들."""
    from score import editing as ed
    from score.model import Element, _alter_map
    import itertools
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    fixed = []

    def _dir_of(e, il):
        st_ = getattr(e, "src_stem", None)
        if st_ and e.src_bbox:
            hy = e.src_bbox[1] + e.src_bbox[3] / 2.0
            if st_[1] < hy - 0.8 * il and st_[2] <= hy + 0.8 * il:
                return "up"
            if st_[2] > hy + 0.8 * il and st_[1] >= hy - 0.8 * il:
                return "down"
        if e.src_bbox:
            x, y, w, h = e.src_bbox
            return _stem_dir(gray, (int(x), int(y), int(x + w), int(y + h)), il)
        return None

    def _good(m, cap):
        return ed.measure_status(m, cap) == "ok" and not ed._same_stem_lone_conflict(m, cap)

    for m in score.measures:
        if getattr(m, "source_as_is", False) or getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system)
        if not grp:
            continue
        cap = ed._capacity_of(score, m)
        for sn in range(1, len(grp) + 1):
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            voices = sorted({e.voice_no for e in mine})
            if len(voices) < 2 or _good(m, cap):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            notes_ = [e for e in mine if e.kind == "note"]
            if any(getattr(e, "in_triplet", False) for e in mine):
                continue
            dirs = {id(e): _dir_of(e, il) for e in notes_}
            if not notes_ or any(d is None for d in dirs.values()) or len(set(dirs.values())) != 2:
                continue
            # 화음은 한 방향이어야 한다
            cg = {}
            for e in notes_:
                if e.chord_group not in (-1, None):
                    cg.setdefault(e.chord_group, set()).add(dirs[id(e)])
            if any(len(v) > 1 for v in cg.values()):
                continue
            # 화음 묶음이 아직 어긋난 마디(자리·길이가 다른 음이 한 묶음)는 뒤 단계에 맡긴다 — 여기서 '맞음'이 되면
            # 뒤의 화음 정리가 건너뛴다(뭉게구름 6마디)
            bad_cg = False
            for g_ in {e.chord_group for e in notes_ if e.chord_group not in (-1, None)}:
                mem = [e for e in notes_ if e.chord_group == g_]
                if len({(e.duration_base, e.dotted) for e in mem}) > 1 \
                        or max(e.src_x for e in mem) - min(e.src_x for e in mem) > 1.2 * il:
                    bad_cg = True
            if bad_cg:
                continue
            old_voice = [(e, e.voice_no) for e in mine]
            vmap = {"up": 1, "down": 2}
            # 쉼표: 원래 성부의 음표들이 주로 간 쪽으로(없으면 1성부)
            # [v7.51] 쉼표는 세로 자리로: 오선 가운데 줄 반 칸 아래까지는 위 성부, 그 아래는 아래 성부(옹헤야: 쉬는
            # 성부의 2분쉼표를 오선 위·아래로 따로 적음)
            for e in mine:
                if e.kind != "note":
                    cy_ = (e.src_bbox[1] + e.src_bbox[3] / 2.0) if e.src_bbox else ys[2]
                    e._nv = 1 if cy_ <= ys[2] + 0.5 * il else 2
            for e in notes_:
                e._nv = vmap[dirs[id(e)]]
            for e in mine:
                e.voice_no = e._nv
            vdir = {1: "up", 2: "down"}

            def _revert():
                for e, v0 in old_voice:
                    e.voice_no = v0

            xs_have = [(e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0)
                       for e in mine if e.src_bbox]
            heads = [b for b in blobs if b.get("kind") == "head" and b.get("measure") == m.number
                     and b.get("staff_no") == sn and b.get("from_omr") and not b.get("hollow")
                     and (b["box"][3] - b["box"][1]) >= 0.72 * il
                     and all(abs((b["box"][0] + b["box"][2]) / 2.0 - x) > 0.6 * il
                             or abs((b["box"][1] + b["box"][3]) / 2.0 - y) > 0.4 * il for x, y in xs_have)]
            if len(heads) > 6:
                _revert()
                continue
            cl = staff_clefs.get(m.system) or []
            clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
            for mm in sorted(score.measures, key=lambda q: q.number):
                if mm.system != m.system or mm.number > m.number:
                    continue
                for e in sorted(mm.elements, key=lambda e: e.src_x):
                    if e.staff_no == sn and e.clef_change:
                        clef = e.clef_change
            kmap = _alter_map(score.key_at(m.number))
            # 넣을 머리(기둥 방향 → 성부, 꼬리 수 → 길이, 오른쪽 점)
            new_els = []
            for b in sorted(heads, key=lambda b: b["box"][0]):
                dirn = _stem_dir(gray, b["box"], il)
                vo = next((v for v, d in vdir.items() if d == dirn), None)
                ns = _blob_flag_strokes(gray, b["box"], dirn, il) if vo else None
                if vo is None or ns is None:
                    continue
                x0, y0, x1, y1 = b["box"]
                dia = _DIA_TOP.get(clef, 38) - int(round(((y0 + y1) / 2.0 - ys[0]) / (il / 2.0)))
                step, octave = _STEP[dia % 7], dia // 7
                alt_ = kmap.get(step, 0)
                for q in sorted(mine, key=lambda q: q.src_x):       # 마디 안 앞쪽 임시표가 이어진다
                    if q.kind == "note" and q.src_x < x0 and (q.step, q.octave) == (step, octave) and q.accidental:
                        alt_ = q.alter
                el = Element(kind="note", duration_base={0: 4, 1: 8, 2: 16}.get(ns, 16),
                             dotted=_ink_dot_right(gray, b["box"], il), step=step,
                             octave=octave, alter=alt_, src_bbox=(x0, y0, x1 - x0, y1 - y0), src_x=x0,
                             staff_no=sn, voice_no=vo, synthetic=True)
                el.stem_dir_img = dirn
                el.auto_added = True
                new_els.append((el, b))
            # 꼬리 수와 다른 지금 길이(빔 없는 채운 머리)
            durs = []
            via_beam = set()
            for e in mine:
                if e.kind != "note" or e.duration_base < 2 or getattr(e, "beam_group", -1) != -1 or not e.src_bbox:
                    continue
                if e.duration_base == 2:                     # 2분으로 읽었지만 머리가 채워져 있을 때만 다시 본다
                    x, y, w, h = [int(v) for v in e.src_bbox]
                    core = gray[y + h // 3:y + h - h // 3, x + w // 3:x + w - w // 3]
                    if not core.size or (core < 140).mean() < 0.85:
                        continue
                if getattr(e, "src_stem", None):
                    nb = _beam_at_stem(gray, e, il)
                    if nb:
                        # 빔 묶음 끝의 음은 줄 수가 덜 세어진다 — 같은 방향 이웃(3.5칸 안)의 줄 수와 큰 쪽을 따른다
                        for q in mine:
                            if q is not e and q.kind == "note" and getattr(q, "src_stem", None) \
                                    and dirs[id(q)] == dirs[id(e)] and abs(q.src_x - e.src_x) <= 3.5 * il:
                                nb = max(nb, _beam_at_stem(gray, q, il) or 0)
                    fb = (8 if nb == 1 else 16) if nb else _flag_base(gray, e, il)
                    if nb:
                        via_beam.add(id(e))
                else:
                    x, y, w, h = e.src_bbox
                    ns = _blob_flag_strokes(gray, (int(x), int(y), int(x + w), int(y + h)), dirs[id(e)], il)
                    fb = None if ns is None else {0: 4, 1: 8, 2: 16}.get(ns, 16)
                if fb and fb != e.duration_base:
                    durs.append((e, fb))
            if len(durs) > 5:
                _revert()
                continue
            best = None
            # 꼬리 수가 말하는 길이를 되도록 많이 따른다(앞 쉼표를 생략한 성부는 '덜 고친' 조합도 박이 맞아 버린다)
            m.elements.extend(el for el, _b in new_els)
            uh0 = getattr(m, "unexplained_heads", None)
            if uh0 and len(new_els) >= len(heads):
                m.unexplained_heads = {k_: v_ for k_, v_ in uh0.items() if k_ != sn}   # 넣을 머리가 그 전부
            for k in range(len(durs), -1, -1):
                for combo in itertools.combinations(durs, k):
                    old = [(e, e.duration_base) for e, _fb in combo]
                    for e, fb in combo:
                        e.duration_base = fb
                    good = _good(m, cap)
                    for e, b0 in old:
                        e.duration_base = b0
                    if good:
                        best = combo
                        break
                if best is not None:
                    break
            m.unexplained_heads = uh0
            if best is None:
                for el, _b in new_els:
                    m.elements.remove(el)
                _revert()
                continue
            for e, fb in best:
                e.duration_base = fb
            # 빔으로 길이를 정한 이웃 음들은 한 빔 묶음으로(꼬리 대신 빔으로 그려지게)
            bm = sorted((e for e, _fb in best if id(e) in via_beam), key=lambda e: e.src_x)
            nxt = max((q.beam_group for mm in score.measures for q in mm.elements
                       if q.beam_group is not None), default=-1) + 1
            k0 = 0
            while k0 < len(bm):
                k1 = k0
                while k1 + 1 < len(bm) and bm[k1 + 1].voice_no == bm[k0].voice_no \
                        and bm[k1 + 1].src_x - bm[k1].src_x <= 4.0 * il:
                    k1 += 1
                if k1 > k0:
                    for q in bm[k0:k1 + 1]:
                        q.beam_group = nxt
                    nxt += 1
                k0 = k1 + 1
            for el, b in new_els:
                b["kind"] = "done"
            m.elements.sort(key=lambda e: (e.src_x, e.staff_no))
            fixed.append(m.number)
    return sorted(set(fixed))


def recover_heads_in_ok_measures(score, blobs, gray, staff_groups):
    """[v7.71] 박자가 '맞음'인 한 성부 마디에 Audiveris가 읽고도 버린 머리가 있으면(숨은 오류 — 실수 23마디: 8분음표
    여덟 개 중 마지막을 버리고 셋째를 4분으로 읽어 박이 맞아 버림), 그 머리를 꼬리 수 길이로 넣고, 빔 없는 음들의 길이를
    꼬리 수대로 고쳐 마디가 다시 '맞음'이 될 때만 둔다(지금 길이와 다른 음이 적어도 하나 고쳐져야 한다).
    반환: 고친 마디 번호들."""
    from score import editing as ed
    from score.model import Element, _alter_map
    import itertools
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    fixed = []
    for m in score.measures:
        if getattr(m, "source_as_is", False):
            continue
        grp = (staff_groups or {}).get(m.system)
        if not grp:
            continue
        cap = ed._capacity_of(score, m)
        if ed.measure_status(m, cap) != "ok":
            continue
        for sn in range(1, len(grp) + 1):
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if not mine or len({e.voice_no for e in mine}) != 1 or any(getattr(e, "in_triplet", False) for e in mine):
                continue
            if any(e.chord_group not in (-1, None) for e in mine):
                continue
            vo = mine[0].voice_no
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            xs_have = [(e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0)
                       for e in mine if e.src_bbox]
            heads = [b for b in blobs if b.get("kind") == "head" and b.get("measure") == m.number
                     and b.get("staff_no") == sn and b.get("from_omr") and not b.get("hollow")
                     and (b["box"][3] - b["box"][1]) >= 0.72 * il
                     and all(abs((b["box"][0] + b["box"][2]) / 2.0 - x) > 0.6 * il
                             or abs((b["box"][1] + b["box"][3]) / 2.0 - y) > 0.4 * il for x, y in xs_have)]
            if not heads or len(heads) > 2:
                continue
            cl = staff_clefs.get(m.system) or []
            clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
            for mm in sorted(score.measures, key=lambda q: q.number):
                if mm.system != m.system or mm.number > m.number:
                    continue
                for e in sorted(mm.elements, key=lambda e: e.src_x):
                    if e.staff_no == sn and e.clef_change:
                        clef = e.clef_change
            kmap = _alter_map(score.key_at(m.number))
            new_els = []
            for b in sorted(heads, key=lambda b: b["box"][0]):
                dirn = _stem_dir(gray, b["box"], il)
                ns = _blob_flag_strokes(gray, b["box"], dirn, il) if dirn else None
                if ns is None:
                    new_els = []
                    break
                x0, y0, x1, y1 = b["box"]
                dia = _DIA_TOP.get(clef, 38) - int(round(((y0 + y1) / 2.0 - ys[0]) / (il / 2.0)))
                step, octave = _STEP[dia % 7], dia // 7
                alt_ = kmap.get(step, 0)
                for q in sorted(mine, key=lambda q: q.src_x):
                    if q.kind == "note" and q.src_x < x0 and (q.step, q.octave) == (step, octave) and q.accidental:
                        alt_ = q.alter
                el = Element(kind="note", duration_base={0: 4, 1: 8, 2: 16}.get(ns, 16),
                             dotted=_ink_dot_right(gray, b["box"], il), step=step, octave=octave, alter=alt_,
                             src_bbox=(x0, y0, x1 - x0, y1 - y0), src_x=x0, staff_no=sn, voice_no=vo, synthetic=True)
                el.stem_dir_img = dirn
                el.auto_added = True
                new_els.append((el, b))
            if not new_els:
                continue
            durs = []
            for e in mine:
                if e.kind != "note" or e.duration_base < 4 or getattr(e, "beam_group", -1) != -1 \
                        or not getattr(e, "src_stem", None):
                    continue
                fb = _flag_base(gray, e, il)
                if fb and fb != e.duration_base:
                    durs.append((e, fb))
            if not durs or len(durs) > 4:
                continue
            m.elements.extend(el for el, _b in new_els)
            uh0 = getattr(m, "unexplained_heads", None)
            if uh0 and len(new_els) >= len(heads):
                m.unexplained_heads = {k_: v_ for k_, v_ in uh0.items() if k_ != sn}
            best = None
            for k in range(len(durs), 0, -1):
                for combo in itertools.combinations(durs, k):
                    old = [(e, e.duration_base) for e, _fb in combo]
                    for e, fb in combo:
                        e.duration_base = fb
                    good = ed.measure_status(m, cap) == "ok" and not ed._same_stem_lone_conflict(m, cap)
                    for e, b0 in old:
                        e.duration_base = b0
                    if good:
                        best = combo
                        break
                if best is not None:
                    break
            if best is None:
                m.unexplained_heads = uh0
                for el, _b in new_els:
                    m.elements.remove(el)
                continue
            for e, fb in best:
                e.duration_base = fb
            for _el, b in new_els:
                b["kind"] = "done"
            m.elements.sort(key=lambda e: (e.src_x, e.staff_no))
            fixed.append(m.number)
    return sorted(set(fixed))


def fix_inner_beam_levels(score, gray, staff_groups):
    """[v9.71] 빔 묶음 안에서 16분 자리가 뒤바뀐 것(16-16-8을 16-8-16으로) — 길이의 합이 같아 박자 검사로는 드러나지 않는다.
    이웃한 두 기둥 사이의 빔 줄 수를 원본에서 세어, 합은 그대로인데 배치가 다르면 원본을 따른다. 반환: 알림 문구 목록."""
    if gray is None:
        return []
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        by = {}
        for e in m.elements:
            if e.src_bbox and not e.is_grace and e.staff_no - 1 < len(grp):
                by.setdefault((e.staff_no, e.voice_no), []).append(e)
        runs = []                                          # 빔으로 이어진 이웃 음의 줄(묶음 번호가 없는, 되살린 음도)
        for (sn, _v), seq in by.items():
            il = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
            seq.sort(key=lambda e: e.src_bbox[0])
            cur = []
            for e in seq:
                if e.kind == "note" and e.duration_base in (8, 16) and not getattr(e, "src_stem", None):
                    e.src_stem = _find_stem(gray, e.src_bbox, il)
                ok = e.kind == "note" and e.duration_base in (8, 16) and getattr(e, "src_stem", None)
                if ok and cur and (cur[-1].beam_group == e.beam_group or -1 in (cur[-1].beam_group, e.beam_group)) \
                        and _pair_beam_levels(gray, cur[-1], e, il):
                    cur.append(e)
                else:
                    runs.append((sn, cur))
                    cur = [e] if ok else []
            runs.append((sn, cur))
        for sn, g in runs:
            if len(g) < 3 or {e.duration_base for e in g} != {8, 16} or any(
                    e.dotted or e.chord_group not in (-1, None) or getattr(e, "in_triplet", False)
                    or not getattr(e, "src_stem", None) for e in g):
                continue
            il = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
            g.sort(key=lambda e: e.src_stem[0])
            lv = [_pair_beam_levels(gray, a, b, il) for a, b in zip(g, g[1:])]
            if min(lv) < 1:
                continue
            new = [16 if max(lv[max(0, i - 1):i + 1] or [0]) >= 2 else 8 for i in range(len(g))]
            old = [e.duration_base for e in g]
            if new != old and sorted(new) == sorted(old):
                for e, b in zip(g, new):
                    e.duration_base = b
                    e.src_beams = None
                out.append(m.number)
    return ["빔 줄 수를 원본에서 세어 16분음표 자리를 바로잡았습니다: " + ", ".join(f"{q}마디" for q in out)] if out else []


def _far_heads(gray, m, grp):
    """[v9.71] 오선에서 2.5칸보다 멀리(덧줄 두 줄 바깥 — G3 등) 있어 '읽히지 않은 잉크' 목록에 들지 않은 까만 머리. 기둥이 오선 쪽으로
    뻗은 것만 받는다. 반환: 머리 덩어리 목록(find_unrecognized와 같은 꼴)."""
    bd = getattr(m, "_src_bounds", None)
    out = []
    if not bd:
        return out
    H, W = gray.shape[:2]
    for i, ys in enumerate(grp):
        il = (ys[4] - ys[0]) / 4.0
        xa, xb = int(max(0, bd[0])), int(min(W, bd[1]))
        for y0, y1, below in ((ys[4] + 1.7 * il, ys[4] + 4.6 * il, True), (ys[0] - 4.6 * il, ys[0] - 1.7 * il, False)):
            ya, yb = int(max(0, y0)), int(min(H, y1))
            if yb - ya < il or xb - xa < il:
                continue
            r = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            k = max(3, int(0.55 * il))
            r = cv2.morphologyEx(r, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            n, _l, st, _c = _ccs(r, 8)
            for j in range(1, n):
                x, y, w, h, ar = (int(v) for v in st[j])
                if not (1.0 * il <= w <= 1.7 * il and 0.75 * il <= h <= 1.25 * il and ar >= 0.6 * w * h) or y == 0 or y + h >= yb - ya:
                    continue
                box = (x + xa, y + ya, x + xa + w, y + ya + h)
                if any(e.src_bbox and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - (box[0] + box[2]) / 2.0) < 0.9 * il
                       for e in m.elements if e.staff_no == i + 1):
                    continue
                ok_, hol = _is_head_ink(gray, box, il)
                s = _find_stem(gray, (box[0], box[1], w, h), il) if ok_ and not hol else None
                if not s or s[2] - s[1] < 2.4 * il or (s[1] < box[1] - 1.5 * il) != below:
                    continue
                out.append({"kind": "head", "box": box, "line": m.system, "staff_no": i + 1, "il": il, "hollow": False,
                            "measure": m.number, "far": True})
    return out


def recount_flags_ok(score, gray, staff_groups, blobs=None):
    """[v7.00] 검산은 맞지만 꼬리 수가 원본과 다른 마디(Sorry Sorry 7마디: 8분음표 여덟 개 가운데 하나를 4분으로, 둘을
    16분으로 읽어 합이 우연히 4박). 빔 없는 음표의 꼬리를 원본에서 다시 세어 둘 이상이 다르고, 센 대로 바꿔도
    마디가 정확히 맞으면 원본 쪽을 따른다."""
    from score import editing as ed
    good = ("ok", "anacrusis", "time_change")
    out = []
    st_all = ed.validate(score)
    for m in score.measures:
        if (st_all.get(m.number) or ("",))[0] not in good or getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        cand, n_seen = [], 0
        for e in m.elements:
            if e.kind != "note" or e.is_grace or e.duration_base not in (4, 8, 16, 32) or e.dotted or not e.src_bbox \
                    or e.staff_no - 1 >= len(grp) or getattr(e, "chord_group", -1) not in (-1, None) \
                    or (e.beam_group is not None and e.beam_group >= 0) or getattr(e, "in_triplet", False):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            if getattr(e, "src_stem", None):
                if _beam_at_stem(gray, e, il):
                    continue
                fl = _flag_strokes(gray, e, il)
                if fl >= 2 and _flag_base(gray, e, il) == 32:
                    fl = 3
            elif getattr(e, "stem_dir_img", None) in ("up", "down"):      # 자동으로 넣은 음(기둥 자리 모름)
                x_, y_, w_, h_ = e.src_bbox
                fl = _blob_flag_strokes(gray, (x_, y_, x_ + w_, y_ + h_), e.stem_dir_img, il)
            else:
                continue
            n_seen += 1
            base = {0: 4, 1: 8, 2: 16, 3: 32}.get(fl)
            if base is not None and base != e.duration_base:
                cand.append((e, base))
        # [v9.71] 하나만 다르더라도 그 마디에 설명 안 된 음표 잉크가 남아 있으면(상록수류 15마디: 16분을 4분으로 읽어 합이 맞자
        #         마지막 점8분음표를 빠뜨림) 꼬리대로 고치고 빠진 음을 찾아 본다
        lost = False
        if len(cand) == 1 and cand[0][1] > cand[0][0].duration_base and blobs is not None:
            if not any(b.get("measure") == m.number and b.get("kind") == "head" for b in blobs):
                blobs += _far_heads(gray, m, grp)
            lost = any(b.get("measure") == m.number and b.get("kind") == "head" for b in blobs)
        if (len(cand) < 2 and not lost) or any(b == 4 for _e, b in cand):
            continue                                   # 꼬리가 안 보여 4분으로 바꾸는 것은 하지 않는다(가려진 꼬리)
        saved = [(e, e.duration_base) for e, _b in cand]
        for e, b in cand:
            e.duration_base = b
        n_el = list(m.elements)
        # [v7.13] 고쳤더니 모자라면 함께 놓친 쉼표(32분 꼬리 음 둘레의 32분·16분쉼표)를 원본에서 찾아 본다
        for _k in range(3):
            if (ed.validate(score).get(m.number) or ("",))[0] != "under":
                break
            try:
                if not recover_rests(score, gray, staff_groups, only=m.number):
                    break
            except Exception:
                break
        if lost and (ed.validate(score).get(m.number) or ("",))[0] == "under":
            try:
                recover_dropped_notes(score, blobs, gray, staff_groups, only=m.number)
            except Exception:
                pass
        if (ed.validate(score).get(m.number) or ("",))[0] in good:
            out.append(m.number)
        else:
            m.elements[:] = n_el
            for e, b in saved:
                e.duration_base = b
    return [f"꼬리 수를 원본에서 다시 세어 음표 길이를 고쳤습니다: {', '.join(str(n) for n in out)}마디"] if out else []


def recover_rests(score, gray, staff_groups, _dbg=None, only=None):
    """[v4.00] 마디가 '부족'하고 오선 안에 읽히지 않은 쉼표(4분·8분·16분)가 그려져 있으면 넣는다.
    (성가 480번 끝 마디: 4분음표 뒤 8분쉼표를 Audiveris가 내보내지 않음)
    기존 요소와 겹치지 않는 자리의 잉크에서 오선을 걷어 내고 글꼴 쉼표 모양과 비교(0.70 이상, 폭 0.7칸 이상).
    찾은 쉼표 길이의 합이 모자란 길이와 같고, 넣은 뒤 마디가 정확히 맞을 때만 유지."""
    from . import brush
    from score import editing as ed
    from score.model import Element
    H, W = gray.shape[:2]
    good = ("ok", "anacrusis", "time_change")
    done = []
    for m in sorted(score.measures, key=lambda q: q.number):
        st = ed.validate(score).get(m.number)
        if only is not None and m.number != only:
            continue
        if not st or st[0] != "under" or getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system)
        if not grp:
            continue
        missing = st[2] - st[1]
        for sn in sorted({e.staff_no for e in m.elements}):
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if sn - 1 >= len(grp) or len({e.voice_no for e in mine}) != 1 or not mine:
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            have = [(e.src_bbox[0] - 0.5 * il, e.src_bbox[0] + e.src_bbox[2] + 0.5 * il) for e in mine if e.src_bbox]
            if not have:
                continue
            # 마디 가로 범위: 같은 줄의 앞·뒤 마디 요소 사이
            same = sorted((q for q in score.measures if q.system == m.system), key=lambda q: q.number)
            i = same.index(m)
            lo = max([e.src_bbox[0] + e.src_bbox[2] for e in same[i - 1].elements if e.src_bbox] + [0]) if i > 0 else 0
            lo = max(lo + 0.5 * il, min(a for a, _b in have) - 6 * il)
            hi = min([e.src_bbox[0] for e in same[i + 1].elements if e.src_bbox] + [W]) if i + 1 < len(same) else W
            hi = min(hi - 0.5 * il, max(b for _a, b in have) + 12 * il)
            xa, xb = int(max(0, lo)), int(min(W, hi))
            ya, yb = int(max(0, ys[0] - 0.3 * il)), int(min(H, ys[4] + 0.3 * il))
            if xb - xa < il:
                continue
            reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.6 * il)), 1))
            wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, hk)
            vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(2, int(0.28 * il))))
            thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, vk)
            clean = reg & ~(wide & ~thick & 1)
            clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))   # 오선 자리에서 끊긴 것 잇기
            n, lab, stt, _c = _ccs(clean, 8)
            found = []
            for j in range(1, n):
                bx, by, bw, bh, ar = (int(v) for v in stt[j])
                if not (0.9 * il <= bh <= 3.3 * il and 0.7 * il <= bw <= 1.5 * il):
                    continue
                gx0, gx1 = xa + bx, xa + bx + bw
                if any(gx1 > a and gx0 < b for a, b in have):
                    continue
                if bh > 3.6 * il:
                    continue
                ink = reg[by:by + bh, bx:bx + bw].astype(bool)
                best = (0.0, None)
                second = 0.0
                for base, ch in _REST_GLYPH.items():
                    v = 0.0
                    for f in (0.8, 0.9, 1.0, 1.1, 1.2):
                        t = brush._template(ch, 4 * il * f)
                        if t is None or not (0.6 <= t.shape[0] / max(1, bh) <= 1.6 and 0.6 <= t.shape[1] / max(1, bw) <= 1.6):
                            continue
                        v = max(v, brush._iou_centered(ink, t))
                    if v > best[0]:
                        second = best[0]
                        best = (v, base)
                    else:
                        second = max(second, v)
                if _dbg is not None:
                    _dbg.append((m.number, gx0, ya + by, bw, bh, round(best[0], 2), best[1], round(second, 2)))
                if best[0] >= 0.70 and best[0] - second >= 0.10:
                    found.append((gx0, ya + by, bw, bh, best[1]))
            if not found:
                continue
            if abs(sum(4.0 / b for *_x, b in found) - missing) > 1e-6:
                continue
            voice = mine[0].voice_no
            added = []
            for gx, gy, bw, bh, base in found:
                el = Element(kind="rest", duration_base=base, dotted=False, src_bbox=(gx, gy, bw, bh), src_x=gx,
                             staff_no=sn, voice_no=voice)
                el.auto_added = True
                m.elements.append(el)
                added.append(el)
            if ed.validate(score).get(m.number, ("",))[0] in good:
                done.append(f"{m.number}마디 쉼표 {len(added)}개")
                break
            for el in added:
                m.elements.remove(el)
    return [f"원본에 그려져 있는데 읽히지 않은 쉼표를 넣었습니다: " + ", ".join(done)] if done else []


def merge_sequential_voices(score, staff_groups):
    """[v7.92] '부족' 마디에서 한 보표의 성부들이 같은 자리에 겹치지 않고 앞뒤로만 이어지면(Audiveris가 박을 못 맞춰
    성부를 쪼갠 것) 한 성부로 모은다 — 빠진 머리 되살리기(recover_dropped_notes)가 한 성부 보표만 다루기 때문
    (통일비빔밥 19마디). 반환: [(요소, 원래 성부)] — 되돌릴 때 쓴다."""
    from score import editing as ed
    saved = []
    rep = ed.validate(score)
    for m in score.measures:
        st = rep.get(m.number)
        if not st or st[0] != "under" or getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        for sn in sorted({e.staff_no for e in m.elements}):
            els = [e for e in m.elements if e.staff_no == sn and e.kind in ("note", "rest") and not e.is_grace]
            if len({e.voice_no for e in els}) < 2 or any(not e.src_bbox for e in els) or sn - 1 >= len(grp):
                continue
            il = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
            slots = {}
            for e in els:
                k = e.chord_group if (e.kind == "note" and e.chord_group != -1) else id(e)
                slots.setdefault(k, []).append(e)
            xs = sorted(g[0].src_bbox[0] for g in slots.values())
            if any(b - a < 0.8 * il for a, b in zip(xs, xs[1:])):
                continue
            v0 = min(e.voice_no for e in els)
            for e in els:
                if e.voice_no != v0:
                    saved.append((e, e.voice_no))
                    e.voice_no = v0
    return saved


_OMR_REST_BASE = {"WHOLE_REST": 1, "HALF_REST": 2, "QUARTER_REST": 4, "EIGHTH_REST": 8, "ONE_16TH_REST": 16,
                  "ONE_32ND_REST": 32}


def recover_omr_rests(score, omr_path, staff_groups, sheet=None):
    """[v7.92] Audiveris가 찾아 놓고(.omr에 쉼표·셈점이 있음) 박자에 넘친다며 내보내지 않은 쉼표를 넣는다.
    (통일비빔밥 17·18·21·22마디 윗보표: 12/8을 6/8로 읽어 점4분쉼표 둘을 버림 — 박자표를 바로잡은 뒤 되살림)
    보표가 한 성부이고 모자란 길이가 그 마디 그 보표의 '쓰이지 않은 쉼표' 길이 합과 정확히 같을 때만 넣는다."""
    from score.model import Element
    from score import editing as ed
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet or getattr(score, "_omr_sheet", 1))
    except Exception:
        return []
    rests, dots = [], []
    for el in root.iter():
        if el.tag not in ("rest", "augmentation-dot"):
            continue
        b = el.find("bounds")
        if b is None:
            continue
        try:
            box = tuple(float(b.get(k)) for k in ("x", "y", "w", "h"))
        except (TypeError, ValueError):
            continue
        if el.tag == "rest":
            base = _OMR_REST_BASE.get(el.get("shape") or "")
            if base:
                rests.append((box, base))
        else:
            dots.append(box)
    if not rests:
        return []
    done = []
    for m in sorted(score.measures, key=lambda q: q.number):
        if getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd or bd[1] > 1e8:
            continue
        cap = ed._capacity_of(score, m)
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if not mine or len({e.voice_no for e in mine}) != 1:
                continue
            v = mine[0].voice_no
            have = m.quarter_sum_by_voice(cap).get((sn, v), 0.0)
            need = cap - have
            if need < 0.24:
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            occ = [(e.src_bbox[0] - 0.2 * il, e.src_bbox[0] + e.src_bbox[2] + 0.2 * il) for e in mine if e.src_bbox]
            cand = []
            for (x, y, w, h), base in rests:
                cx, cy = x + w / 2.0, y + h / 2.0
                if not (bd[0] < cx < bd[1] and ys[0] - 0.5 * il <= cy <= ys[4] + 0.5 * il):
                    continue
                if any(x + w > a and x < b_ for a, b_ in occ):
                    continue
                dotted = any(x + w <= dx <= x + w + 1.4 * il and y - 0.3 * il <= dy_ + dh / 2.0 <= y + h + 0.3 * il
                             for dx, dy_, dw, dh in dots)
                cand.append((x, y, w, h, base, dotted))
            if not cand:
                continue
            tot = sum(4.0 / c[4] * (1.5 if c[5] else 1.0) for c in cand)
            if abs(tot - need) > 1e-6:
                continue
            added = []
            for x, y, w, h, base, dotted in cand:
                el = Element(kind="rest", duration_base=base, dotted=dotted, src_bbox=(int(x), int(y), int(w), int(h)),
                             src_x=int(x), staff_no=sn, voice_no=v)
                el.auto_added = True
                m.elements.append(el)
                added.append(el)
            if abs(m.quarter_sum_by_voice(cap).get((sn, v), 0.0) - cap) < 1e-6:
                m.elements.sort(key=lambda e: (e.src_x if e.src_x is not None else 0))
                done.append(f"{m.number}마디")
            else:
                for el in added:
                    m.elements.remove(el)
    return [f"Audiveris가 찾고도 내보내지 않은 쉼표를 넣었습니다: " + ", ".join(done)] if done else []


_OMR_FLAG_BASE = {"FLAG_1": 8, "FLAG_2": 16, "FLAG_3": 32, "FLAG_1_UP": 8, "FLAG_2_UP": 16, "FLAG_3_UP": 32}
_OMR_ARTIC = {"ACCENT": "accent", "TENUTO": "tenuto", "STACCATO": "staccato", "STRONG_ACCENT": "marcato",
              "STACCATISSIMO": "staccatissimo"}


def recover_omr_events(score, omr_path, staff_groups, sheet=None, gray=None):
    """[v7.93] Audiveris가 찾아 놓고(.omr에 머리·기둥·꼬리·쉼표·셈점이 있음) 내보내지 않은 음표와 쉼표를 함께 넣는다.
    박자를 잘못 알고 넘친다며 버린 경우(통일비빔밥 19·23·25마디 — 23마디는 점4분쉼표+4분+8분, 25마디는 악센트 4분 셋).
    길이: 검은 머리+기둥=4분, 꼬리 1·2개=8·16분, 빔 줄 수, 빈 머리+기둥=2분, 빈 머리=온, 오른쪽 셈점은 점.
    한 보표가 한 성부(또는 앞뒤로만 이어진 성부들)이고, 모자란 길이가 '쓰이지 않은 음·쉼표' 길이 합과 정확히 같을 때만
    (음+쉼표, 음만, 쉼표만 차례로 맞춰 봄) 넣는다. 머리 근처의 악센트·테누토·스타카토도 붙인다."""
    from score.model import Element, _alter_map
    from score import editing as ed
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet or getattr(score, "_omr_sheet", 1))
    except Exception:
        return []
    items = {"head": [], "rest": [], "augmentation-dot": [], "stem": [], "flag": [], "beam": [], "articulation": []}
    for el in root.iter():
        if el.tag not in items:
            continue
        if el.tag == "articulation" and float(el.get("grade") or 0) < 0.5:
            continue
        b = el.find("bounds")
        if b is None:
            continue
        try:
            box = tuple(float(b.get(k)) for k in ("x", "y", "w", "h"))
        except (TypeError, ValueError):
            continue
        items[el.tag].append((box, el.get("shape") or ""))
    if not items["head"] and not items["rest"]:
        return []
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    done = []
    rep = ed.validate(score)
    for m in sorted(score.measures, key=lambda q: q.number):
        if getattr(m, "free_meter", False) or (rep.get(m.number) or ("",))[0] != "under":
            continue
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd or bd[1] > 1e8:
            continue
        cap = ed._capacity_of(score, m)
        # [v8.21] 통째로 빈 마디(Audiveris가 꼬리를 이음줄로 읽어 리듬을 못 맞추자 마디를 비워 내보냄 — 싫어도 싫어도
        # 7마디)도 본다: 보표마다 .omr의 머리·기둥·꼬리로 채워 본다
        for sn in (sorted({e.staff_no for e in m.elements}) or list(range(1, len(grp) + 1))):
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if any(not e.src_bbox for e in mine):
                continue
            xs = sorted({e.src_bbox[0] for e in mine})

            def vsum(es):
                t, seen = 0.0, set()
                for e in es:
                    if e.kind == "note" and e.chord_group != -1:
                        if e.chord_group in seen:
                            continue
                        seen.add(e.chord_group)
                    t += e.quarter_length()
                return t
            multi = False
            if len({e.voice_no for e in mine}) > 1:
                slots = {}
                for e in mine:
                    slots.setdefault(e.chord_group if (e.kind == "note" and e.chord_group != -1) else id(e), e)
                sx = sorted(q.src_bbox[0] for q in slots.values())
                multi = any(b_ - a_ < 0.8 * il for a_, b_ in zip(sx, sx[1:])) or vsum(mine) > cap + 0.01
            if multi:
                # [v8.10] 진짜 여러 성부: 모자란 성부가 꼭 하나이고 나머지는 꽉 찼을 때 그 성부에만 넣는다
                # (오 내 사랑 9마디: 위 성부 8분쉼표·8분 셋·4분 뒤 점8분+16분이 빠짐, 아래 성부 2분음표+2분쉼표는 꽉 참)
                sums = {vv: vsum([e for e in mine if e.voice_no == vv]) for vv in {e.voice_no for e in mine}}
                unders = [vv for vv, t in sums.items() if t < cap - 0.24]
                if len(unders) != 1 or any(t > cap + 0.01 for t in sums.values()):
                    v, have = min(sums), cap          # 성부별로는 못 맞춤 — 아래 '겹친 쉼표' 방법만 해 본다
                else:
                    v = unders[0]
                    have = sums[v]
            else:
                v = min((e.voice_no for e in mine), default=1)
                have = vsum(mine)
            # [v8.10] 다른 음과 같은 자리(세로로 겹침)에 있는 쉼표는 다른 성부의 쉼표일 수 있다 — 그 쉼표를 빼고 나머지를
            # 한 줄로 이었을 때 맞으면 쉼표만 다른 성부로 보낸다(오 내 사랑 5마디: 아래 2분쉼표가 위 성부 G·F 뒤에 붙어 읽힘)
            coll_r = [r for r in mine if r.kind == "rest" and any(
                q.kind == "note" and abs(q.src_bbox[0] - r.src_bbox[0]) < 0.8 * il for q in mine)]
            line_e = [e for e in mine if not any(e is r for r in coll_r)]
            alt = None
            if multi and coll_r:
                lx = sorted({(e.chord_group if (e.kind == "note" and e.chord_group != -1) else id(e)): e.src_bbox[0]
                             for e in line_e}.values())
                if not any(b_ - a_ < 0.8 * il for a_, b_ in zip(lx, lx[1:])):
                    v_main = min((e.voice_no for e in line_e if e.kind == "note"), default=v)
                    v_side = next((r.voice_no for r in coll_r if r.voice_no != v_main), None) \
                        or next(vv for vv in range(1, 9) if vv != v_main)
                    alt = (v_main, v_side, cap - vsum(line_e))
            need = cap - have
            if need < 0.24 and (alt is None or alt[2] < 0.24):
                continue
            occ = [(e.src_bbox[0] - 0.3 * il, e.src_bbox[0] + e.src_bbox[2] + 0.3 * il) for e in mine]

            def free_x(x, w):
                return not any(x + w > a_ and x < b_ for a_, b_ in occ)

            def in_m(x, w, y, h):
                cx, cy = x + w / 2.0, y + h / 2.0
                return bd[0] < cx < bd[1] and ys[0] - 3.5 * il <= cy <= ys[4] + 3.5 * il

            def dotted_at(x, w, y, h):
                return any(x + w <= dx <= x + w + 1.4 * il and y - 0.4 * il <= dy_ + dh / 2.0 <= y + h + 0.4 * il
                           for (dx, dy_, dw, dh), _s in items["augmentation-dot"])
            # 쉼표
            rest_c = []
            for (x, y, w, h), shp in items["rest"]:
                base = _OMR_REST_BASE.get(shp)
                if base and in_m(x, w, y, h) and ys[0] - 0.5 * il <= y + h / 2.0 <= ys[4] + 0.5 * il and free_x(x, w):
                    rest_c.append({"kind": "rest", "x": x, "box": (x, y, w, h), "base": base,
                                   "dot": dotted_at(x, w, y, h)})
            # 머리 → 화음(같은 x) → 길이
            heads = [(x, y, w, h, shp) for (x, y, w, h), shp in items["head"]
                     if in_m(x, w, y, h) and free_x(x, w) and ys[0] - 3.0 * il <= y + h / 2.0 <= ys[4] + 3.0 * il]
            heads.sort()
            chords = []
            for hd in heads:
                if chords and abs(hd[0] - chords[-1][0][0]) < 0.6 * il:
                    chords[-1].append(hd)
                else:
                    chords.append([hd])
            head_c, bad_head = [], False
            for ch in chords:
                x0 = min(h_[0] for h_ in ch)
                x1 = max(h_[0] + h_[2] for h_ in ch)
                y0 = min(h_[1] for h_ in ch)
                y1 = max(h_[1] + h_[3] for h_ in ch)
                void = any("VOID" in h_[4] for h_ in ch)
                whole = any("WHOLE" in h_[4] or "BREVE" in h_[4] for h_ in ch)
                stem = None
                for (sx_, sy_, sw_, sh_), _s in items["stem"]:
                    if x0 - 0.4 * il <= sx_ <= x1 + 0.4 * il and sy_ - 0.9 * il <= (y0 + y1) / 2.0 <= sy_ + sh_ + 0.9 * il:
                        stem = (sx_, sy_, sw_, sh_)
                        break
                if whole:
                    base = 1
                elif void:
                    base = 2 if stem else 1
                elif stem is None:
                    # [v8.10] .omr에 기둥이 없으면 원본 잉크에서 기둥·빔·꼬리를 본다(오 내 사랑 9·10마디 점8분+16분)
                    pr = _ink_stem_probe(gray, (x0, y0, x1 - x0, y1 - y0), il, sn) if gray is not None else None
                    if pr is None:
                        bad_head = True         # 기둥 없는 검은 머리 — 길이를 모름
                        break
                    _pup = pr.stem_dir_img == "up"
                    _nbm = _beam_lines_near(gray, pr.src_stem[0], pr.src_stem[1] if _pup else pr.src_stem[2], _pup, il) \
                        if _beam_reaches_stem(gray, pr.src_stem[0], pr.src_stem[1] if _pup else pr.src_stem[2], _pup, il) is not None else 0
                    nfl = max(_flag_strokes(gray, pr, il) or 0, _beam_at_stem(gray, pr, il) or 0, _nbm)
                    base = min(64, 4 * (2 ** int(nfl)))
                    psx, psy0, psy1 = pr.src_stem
                    stem = (psx, psy0, 1.0, psy1 - psy0)
                else:
                    base = 4
                    sx_, sy_, sw_, sh_ = stem
                    for (fx, fy, fw, fh), shp in items["flag"]:
                        if abs(fx - sx_) <= 0.6 * il and fy < sy_ + sh_ + 0.3 * il and fy + fh > sy_ - 0.3 * il:
                            base = max(base, _OMR_FLAG_BASE.get(shp, 8))
                    nb = sum(1 for (bx_, by_, bw_, bh_), _s in items["beam"]
                             if bx_ - 0.2 * il <= sx_ <= bx_ + bw_ + 0.2 * il and by_ < sy_ + sh_ + 0.3 * il
                             and by_ + bh_ > sy_ - 0.3 * il)
                    if nb:
                        base = max(base, {1: 8, 2: 16}.get(nb, 32))
                    if base == 4 and gray is not None and not nb:
                        # [v8.21] .omr에 꼬리가 없으면 잉크로 꼬리 수(꼬리를 이음줄로 읽은 악보)
                        from score.model import Element as _El2
                        pr2 = _El2(kind="note", duration_base=4, dotted=False, src_bbox=(x0, y0, x1 - x0, y1 - y0),
                                   src_x=x0, staff_no=sn)
                        pr2.src_stem = (sx_, sy_, sy_ + sh_)
                        nf_ = _flag_strokes(gray, pr2, il) or 0
                        if nf_:
                            base = min(64, 4 * (2 ** int(nf_)))
                    if base == 4 and gray is not None and not nb:
                        # [v8.10] .omr에 빔이 없으면 잉크로(Audiveris가 빔을 놓친 악보)
                        from score.model import Element as _El
                        pr = _El(kind="note", duration_base=4, dotted=False, src_bbox=(x0, y0, x1 - x0, y1 - y0),
                                 src_x=x0, staff_no=sn)
                        pr.src_stem = (sx_, sy_, sy_ + sh_)
                        if _beam_reaches_stem(gray, sx_, sy_ if (sy_ + sh_ / 2.0) < (y0 + y1) / 2.0 else sy_ + sh_,
                                              (sy_ + sh_ / 2.0) < (y0 + y1) / 2.0, il) is not None:
                            _up = (sy_ + sh_ / 2.0) < (y0 + y1) / 2.0
                            base = min(64, 4 * (2 ** int(max(_beam_at_stem(gray, pr, il) or 0,
                                                              _beam_lines_near(gray, sx_, sy_ if _up else sy_ + sh_, _up, il)))))
                dot = any(dotted_at(h_[0], h_[2], h_[1], h_[3]) for h_ in ch)
                head_c.append({"kind": "note", "x": x0, "heads": ch, "base": base, "dot": dot, "stem": stem})
            if bad_head:
                head_c = []

            def ql(c):
                return 4.0 / c["base"] * (1.5 if c["dot"] else 1.0)
            pick = None
            for cand in (head_c + rest_c, head_c, rest_c):
                if need >= 0.24 and cand and abs(sum(ql(c) for c in cand) - need) < 1e-6:
                    pick = cand
                    break
            reassign = None
            if pick is None and alt is not None:
                for cand in (head_c + rest_c, head_c, rest_c):
                    if cand and abs(sum(ql(c) for c in cand) - alt[2]) < 1e-6:
                        pick = cand
                        v = alt[0]
                        reassign = alt
                        break
            if pick is None:
                continue
            cl = staff_clefs.get(m.system) or []
            clef0 = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
            saved_v = [(e, e.voice_no) for e in mine]
            if reassign:
                for e in line_e:
                    e.voice_no = reassign[0]
                for r in coll_r:
                    r.voice_no = reassign[1]
            elif not multi:
                for e in mine:
                    e.voice_no = v
            added = []
            for c in sorted(pick, key=lambda c: c["x"]):
                if c["kind"] == "rest":
                    x, y, w, h = c["box"]
                    el = Element(kind="rest", duration_base=c["base"], dotted=c["dot"],
                                 src_bbox=(int(x), int(y), int(w), int(h)), src_x=int(x), staff_no=sn, voice_no=v)
                    el.auto_added = True
                    m.elements.append(el)
                    added.append(el)
                    continue
                clef = clef0
                for mm in sorted(score.measures, key=lambda q: q.number):
                    if mm.system != m.system or mm.number > m.number:
                        continue
                    for e in sorted(mm.elements, key=lambda e: e.src_x or 0):
                        if e.staff_no == sn and e.clef_change and (mm.number < m.number or (e.src_x or 0) <= c["x"]):
                            clef = e.clef_change
                cg = -1
                if len(c["heads"]) > 1:
                    cg = max([q.chord_group for mm in score.measures for q in mm.elements] + [0]) + 1
                for (x, y, w, h, _shp) in c["heads"]:
                    dia = _DIA_TOP.get(clef, 38) - int(round((y + h / 2.0 - ys[0]) / (il / 2.0)))
                    step, octave = _STEP[dia % 7], dia // 7
                    el = Element(kind="note", duration_base=c["base"], dotted=c["dot"], step=step, octave=octave,
                                 alter=_alter_map(score.key_at(m.number)).get(step, 0),
                                 src_bbox=(int(x), int(y), int(w), int(h)), src_x=int(c["x"]), staff_no=sn,
                                 voice_no=v, synthetic=True)
                    el.chord_group = cg
                    el.auto_added = True
                    if c["stem"]:
                        el.stem_dir_img = "up" if c["stem"][1] + c["stem"][3] / 2.0 < y + h / 2.0 else "down"
                    m.elements.append(el)
                    added.append(el)
            st2 = ed.measure_status(m, cap)
            sum2 = m.quarter_sum_by_voice(cap).get((sn, v), 0.0)
            if abs(sum2 - cap) < 1e-6 and (not reassign or st2 == "ok"):
                m.elements.sort(key=lambda e: (e.src_x if e.src_x is not None else 0))
                done.append(f"{m.number}마디 {sn}번째 보표")
                # [v7.94] 악센트 등은 세로로 가장 가까운 머리(두 보표 모두 중에서)의 것 — 위 보표 음 아래에 붙던
                # 아래 보표의 악센트(통일비빔밥 25마디). 신뢰도 0.5 미만(가사 글자를 테누토로 오인 등)은 버린다.
                heads_all = [e for e in m.elements if e.kind == "note" and e.src_bbox]
                for (ax, ay, aw, ah), shp in items["articulation"]:
                    kind = _OMR_ARTIC.get(shp)
                    acx, acy = ax + aw / 2.0, ay + ah / 2.0
                    if not kind or not (bd[0] < acx < bd[1]):
                        continue
                    col = [e for e in heads_all if abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - acx) <= 0.8 * il]
                    if not col:
                        continue
                    near = min(col, key=lambda e: abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - acy))
                    hy = near.src_bbox[1] + near.src_bbox[3] / 2.0
                    if not any(near is q for q in added) or abs(acy - hy) > 6.5 * il or near.articulations:
                        continue
                    if acy > hy and acy - hy > 2.4 * il and acy > ys[4] + 1.0 * il:
                        continue                 # 머리에서 먼 오선 아래 = 가사 자리(가사 글자를 악센트로 오인)
                    if kind in ("staccato", "staccatissimo", "tenuto") and abs(acy - hy) > 2.5 * il:
                        # [v8.21] 작은 점·선은 머리(또는 기둥 끝) 가까이에만 — 멀리 있는 점은 볼타 '1.'의 점 등
                        # (싫어도 싫어도 7마디: 1번 괄호 '1.'의 점을 스타카토로)
                        st0 = None
                        for (sx2, sy2, sw2, sh2), _s2 in items["stem"]:
                            if abs(sx2 - (near.src_bbox[0] + near.src_bbox[2] / 2.0)) < 1.0 * il \
                                    and sy2 - 0.5 * il <= hy <= sy2 + sh2 + 0.5 * il:
                                st0 = (sy2, sy2 + sh2)
                                break
                        if st0 is None or min(abs(acy - st0[0]), abs(acy - st0[1])) > 1.2 * il:
                            continue
                    near.articulations.append({"kind": kind, "above": acy < hy,
                                               "dx": acx - (near.src_bbox[0] + near.src_bbox[2] / 2.0), "dy": acy - hy})
            else:
                for el in added:
                    m.elements.remove(el)
                for e, vv in saved_v:
                    e.voice_no = vv
    return ["Audiveris가 찾고도 내보내지 않은 음표·쉼표를 넣었습니다: " + ", ".join(done)] if done else []


def drop_letter_arcs(score, staff_groups):
    """[v9.10] 코드 이름 'C'·가사 획의 둥근 부분을 읽은 가짜 이음줄을 지운다. 곡선이 두 음 사이 거리의 40%도 안 되게
    짧거나(두 음이 2.5칸 넘게 떨어졌을 때), 두 음의 머리·기둥에서 세로로 2.5칸 넘게 떨어져 있으면 그 두 음의 호가 아니다
    (성가 404번 17·18마디 'C' 위의 작은 모자). 진짜 호가 있으면 뒤의 recover_arcs_ink가 원본에서 다시 찾는다. 반환: 지운 수."""
    msys = {id(e): m.system for m in score.measures for e in m.elements}
    by_staff = {}
    for m in score.measures:
        for e in m.elements:
            if e.kind == "note" and e.src_bbox:
                by_staff.setdefault((m.system, e.staff_no), []).append(e)
    n = 0
    for a in list(score.arcs):
        c = getattr(a, "src_curve", None)
        A, B = a.start, a.stop
        if c is None or not (A.src_bbox and B.src_bbox) or msys.get(id(A)) != msys.get(id(B)):
            continue
        grp = (staff_groups or {}).get(msys.get(id(A))) or []
        if A.staff_no - 1 >= len(grp):
            continue
        il = (grp[A.staff_no - 1][4] - grp[A.staff_no - 1][0]) / 4.0
        dist = abs((B.src_bbox[0] + B.src_bbox[2] / 2.0) - (A.src_bbox[0] + A.src_bbox[2] / 2.0))
        wid = abs(c[6] - c[0])
        lo = hi = None
        for e in (A, B):
            ys_ = [e.src_bbox[1], e.src_bbox[1] + e.src_bbox[3]]
            st_ = getattr(e, "src_stem", None)
            if st_:
                ys_ += [st_[1], st_[2]]
            lo = min(ys_) if lo is None else min(lo, min(ys_))
            hi = max(ys_) if hi is None else max(hi, max(ys_))
        ye = (c[1] + c[7]) / 2.0
        far = max(lo - ye, ye - hi, 0.0)
        if (dist > 2.5 * il and wid < 0.4 * dist) or (far > 2.5 * il and wid < 2.0 * il):
            # 진짜 호가 먼 음에 잘못 이어진 것이면(양 끝 바로 옆에 음 머리가 있다) 지우지 않고 그 음에 다시 잇는다
            up_ = (c[3] + c[5]) / 2.0 < ye
            if c[0] > c[6]:
                c = (c[6], c[7], c[4], c[5], c[2], c[3], c[0], c[1])

            def near(px, py, left):
                best = None
                for e in by_staff.get((msys.get(id(A)), A.staff_no), []):
                    x0, y0, w, h = e.src_bbox
                    dx = (px - (x0 + w / 2.0)) if left else ((x0 + w / 2.0) - px)
                    dy = (y0 - py) if up_ else (py - (y0 + h))
                    if -0.6 * il <= dx <= 1.5 * il and -0.9 * il <= dy <= 1.1 * il and (left or not e.is_grace):
                        d = abs(dx - 0.4 * il) + abs(dy - 0.3 * il)
                        if best is None or d < best[0]:
                            best = (d, e)
                return best[1] if best else None
            A2, B2 = near(c[0], c[1], True), near(c[6], c[7], False)
            if A2 is not None and B2 is not None and B2.src_bbox[0] - A2.src_bbox[0] >= 0.8 * il \
                    and not any(o is not a and o.start is A2 and o.stop is B2 for o in score.arcs):
                a.start, a.stop = A2, B2
                same = A2.step == B2.step and A2.octave == B2.octave and (A2.alter or 0) == (B2.alter or 0)
                old_kind, a.kind = a.kind, "tie" if same and not A2.is_grace else "slur"
                a.src_above = a.above = up_
                _mark_arc(a)
            else:
                old_kind = a.kind
                score.arcs.remove(a)
                n += 1
            if not any(o.start is A and o.kind == old_kind for o in score.arcs):
                setattr(A, "tie_start" if old_kind == "tie" else "slur_start", False)
            if not any(o.stop is B and o.kind == old_kind for o in score.arcs):
                setattr(B, "tie_stop" if old_kind == "tie" else "slur_stop", False)
    return n


def recover_arcs_ink(score, gray, staff_groups, _dbg=None):
    """[v9.10] 잉크에서 출발하는 이음줄 찾기. recover_arcs·_more·_trace는 '음에서 출발해' 호를 찾아서, 그 음에 이미 다른
    호가 있거나(화음 아래 가닥만 읽힘) 씨앗 상자 밖에서 시작하면 놓쳤다. 여기서는 거꾸로 ① 보표 둘레의 가는 선 토막 중
    이미 그린 호·쐐기가 지나지 않는 것을 골라 ② 가운데에서 양쪽으로 따라가 활 모양인지 확인한 다음 ③ 양 끝에 가장
    가까운 음을 찾아 잇는다. 한쪽 끝이 줄 끝(줄 머리)이면 앞뒤 줄의 음으로 잇되, 원본에 없는 반쪽은 그리지 않는다."""
    from score.model import Arc
    if gray is None:
        return []
    H, W = gray.shape[:2]
    by_sys = {}
    for m in score.measures:
        by_sys.setdefault(m.system, []).append(m)
    sids = sorted(by_sys)
    pairs = {(id(a.start), id(a.stop)): a for a in score.arcs}

    def bez(c, n=40):
        t = np.linspace(0, 1, n)
        x1, y1, a1, b1, a2, b2, x2, y2 = c
        return ((1 - t) ** 3 * x1 + 3 * (1 - t) ** 2 * t * a1 + 3 * (1 - t) * t ** 2 * a2 + t ** 3 * x2,
                (1 - t) ** 3 * y1 + 3 * (1 - t) ** 2 * t * b1 + 3 * (1 - t) * t ** 2 * b2 + t ** 3 * y2)
    drawn = []                                             # 이미 그린 곡선의 점
    for a in score.arcs:
        for nm in ("src_curve", "src_curve_a", "src_curve_b"):
            c = getattr(a, nm, None)
            if c is not None:
                drawn.append(bez(c))
        if getattr(a, "src_poly", None):
            drawn.append((np.array([q[0] for q in a.src_poly], float), np.array([q[1] for q in a.src_poly], float)))
    for hp in getattr(score, "hairpins", None) or []:
        if hp.x1 is not None and hp.x2 is not None and hp.y is not None:
            hh = (hp.h or 0) / 2.0
            xs = np.linspace(hp.x1, hp.x2, 40)
            f = np.linspace(0, 1, 40) if hp.kind == "cresc" else np.linspace(1, 0, 40)
            drawn += [(xs, hp.y - hh * f), (xs, hp.y + hh * f)]

    def first_last(sid, sn, last):
        ns = [e for m in by_sys[sid] for e in m.elements if e.kind == "note" and e.src_bbox and e.staff_no == sn
              and not e.is_grace]
        if not ns:
            return []
        x = (max if last else min)(e.src_bbox[0] for e in ns)
        w = ns[0].src_bbox[2]
        return [e for e in ns if abs(e.src_bbox[0] - x) < 0.8 * w]
    n_new = n_snap = 0
    rights, lefts = [], []
    for sid in sids:
        ms = by_sys[sid]
        grp = (staff_groups or {}).get(sid) or []
        bds = [getattr(m, "_src_bounds", None) for m in ms]
        x_end = max((b[1] for b in bds if b and b[1] < 1e8), default=None)
        heads = [e for m in ms for e in m.elements if e.kind == "note" and e.src_bbox]
        rests = [e for m in ms for e in m.elements if e.kind == "rest" and e.src_bbox]
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            notes = [e for e in heads if e.staff_no == sn]
            if il < 8 or len(notes) < 2:
                continue
            ya, yb = int(max(0, ys[0] - 4.0 * il)), int(min(H, ys[4] + 4.0 * il))
            nx0 = min(e.src_bbox[0] for e in notes)
            nx1 = max(e.src_bbox[0] + e.src_bbox[2] for e in notes)
            xa = int(max(0, nx0 - 3.0 * il))
            xb = int(min(W, max(nx1, x_end or 0) + il))
            raw = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            reg = raw.copy()
            lt = max(2, int(round(0.09 * il)))
            on_line = np.zeros(reg.shape[0], bool)
            for ly in [y for g in grp for y in g]:
                r0, r1 = int(round(ly)) - lt - ya, int(round(ly)) + lt - ya
                if r1 < 0 or r0 >= reg.shape[0]:
                    continue
                r0c, r1c = max(0, r0), min(reg.shape[0] - 1, r1)
                on_line[r0c:r1c + 1] = True
                up_ = reg[r0c - 1] if r0c - 1 >= 0 else np.zeros(reg.shape[1], np.uint8)
                dn_ = reg[r1c + 1] if r1c + 1 < reg.shape[0] else np.zeros(reg.shape[1], np.uint8)
                bsum = reg[r0c:r1c + 1].sum(axis=0)
                nz = bsum[bsum > 0]
                lth = int(np.percentile(nz, 25)) if len(nz) else 0
                reg[r0c:r1c + 1, (up_ == 0) & (dn_ == 0) & (bsum <= lth + 1)] = 0
            for e in heads + rests:
                x0_, y0_, w_, h_ = e.src_bbox
                reg[max(0, int(y0_ - ya - 1)):max(0, int(y0_ + h_ - ya + 1)),
                    max(0, int(x0_ - xa - 1)):max(0, int(x0_ + w_ - xa + 1))] = 0
            thinmax = max(3, int(0.42 * il))
            thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((thinmax + 1, 1), np.uint8))
            thin = cv2.subtract(reg, thick)
            n, lab, stt, _c = _ccs(thin, 8)
            comps = [j for j in range(1, n) if stt[j][2] >= 0.6 * il and stt[j][3] <= 0.8 * stt[j][2] + 0.2 * il]
            comps.sort(key=lambda j: -stt[j][2])
            used = np.zeros(reg.shape, bool)
            for dxs, dys_ in drawn:
                ix, iy = np.round(dxs - xa).astype(int), np.round(dys_ - ya).astype(int)
                k = (ix >= 0) & (ix < reg.shape[1]) & (iy >= 0) & (iy < reg.shape[0])
                if k.sum() >= 2:
                    pl = np.stack([ix[k], iy[k]], 1).astype(np.int32)
                    im = np.zeros(reg.shape, np.uint8)
                    cv2.polylines(im, [pl], False, 1, max(3, int(0.7 * il)))
                    used |= im > 0
            flip = reg[:, ::-1]
            WW = reg.shape[1]
            # 기둥·빔을 뺀 잉크의 덩어리 — 호가 덩어리의 대부분이어야 한다(글자 D·C·mp·가사 ㅇ의 둥근 획 거르기)
            stems = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((max(3, int(1.7 * il)), 1), np.uint8))
            beams = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((max(3, int(0.36 * il)), max(3, int(0.9 * il))), np.uint8))
            bare = cv2.subtract(reg, cv2.dilate(cv2.max(stems, beams), np.ones((3, 3), np.uint8)))
            _nb, blab, _sb, _cb = _ccs(bare, 8)
            for j in comps:
                bx, by, bw, bh = (int(v) for v in stt[j][:4])
                cy_, cx_ = np.nonzero(lab[by:by + bh, bx:bx + bw] == j)
                if used[by + cy_, bx + cx_].mean() > 0.4:
                    continue
                colm = np.array([cy_[cx_ == q].mean() if (cx_ == q).any() else np.nan for q in range(bw)])
                good = np.nonzero(~np.isnan(colm))[0]
                if len(good) < 4:
                    continue
                mid = int(good[len(good) // 2])
                q0, q1 = max(0, mid - int(0.4 * il)), mid + int(0.4 * il) + 1
                gg = [q for q in good if q0 <= q < q1]
                sl = float(np.polyfit(gg, colm[gg], 1)[0]) if len(gg) >= 4 else 0.0
                if abs(sl) > 1.0:
                    continue
                sx, sy = bx + mid, by + float(colm[mid])
                pr, b1 = _follow_line(reg, thinmax, sx, sy, sl, il, int(30 * il), int(0.35 * il))
                pf, b2 = _follow_line(flip, thinmax, WW - 1 - sx, sy, -sl, il, int(30 * il), int(0.35 * il))
                pts = [(WW - 1 - q[0], q[1]) for q in pf[::-1]] + pr[1:]
                xs, yv = np.array([q[0] for q in pts], float), np.array([q[1] for q in pts], float)
                span = xs[-1] - xs[0]
                if span < 0.9 * il or b1 + b2 > 0.4 * len(pts):
                    continue
                cf = np.polyfit(xs, yv, 2)
                fit = np.polyval(cf, xs)
                if np.percentile(np.abs(fit - yv), 90) > 0.15 * il:
                    continue
                y1, y2 = float(fit[0]), float(fit[-1])
                ym = float(np.polyval(cf, (xs[0] + xs[-1]) / 2.0))
                sag = ym - (y1 + y2) / 2.0
                above = sag < 0
                if abs(sag) < max(0.12 * il, 0.02 * span) or abs(sag) > 0.35 * span + 0.3 * il \
                        or abs(y2 - y1) > 0.6 * span:
                    continue
                # 이미 그린 호와 겹치면(가운데 60%) 넘어간다
                xi = np.clip(np.round(xs).astype(int), 0, WW - 1)
                yi = np.clip(np.round(fit).astype(int), 0, reg.shape[0] - 1)
                if used[yi, xi].mean() > 0.4:
                    continue
                # 가운데 부분의 위아래가 비어 있어야 한다(글자 획·빔 가장자리 거르기, 오선 줄은 빼고)
                c0, c1 = int(0.2 * len(xi)), int(0.8 * len(xi))
                d = int(round(0.38 * il))
                occ = []
                for sg in (-d, d):
                    yy = np.clip(yi[c0:c1] + sg, 0, reg.shape[0] - 1)
                    v = raw[yy, xi[c0:c1]].astype(float)
                    v[on_line[yy]] = 0
                    occ.append(v.mean() if len(v) else 1.0)
                if max(occ) > 0.4 or sum(occ) > 0.6:
                    continue
                im = np.zeros(reg.shape, np.uint8)
                cv2.polylines(im, [np.stack([xi, yi], 1).astype(np.int32)], False, 1, max(3, int(0.3 * il)))
                ids = np.unique(blab[(im > 0) & (blab > 0)])
                mine = int(((im > 0) & (blab > 0)).sum())
                whole = int(np.isin(blab, ids).sum()) if len(ids) else 0
                cover = mine / whole if whole else 0.0
                if _dbg is not None:
                    _dbg.append(("cover", ms[0].number, int(xs[0] + xa), int(y1 + ya), int(xs[-1] + xa), round(span / il, 1),
                                 round(cover, 2)))
                if cover < (0.75 if span < 2.6 * il else 0.45):
                    continue
                gx1, gx2 = xs[0] + xa, xs[-1] + xa
                gy1, gy2 = y1 + ya, y2 + ya

                def ends(px, py, left):
                    r = []
                    for e in notes:
                        x0, y0, w, h = e.src_bbox
                        cx = x0 + w / 2.0
                        dx = (px - cx) if left else (cx - px)       # 호 끝이 음 머리에서 안쪽으로 떨어진 거리
                        if not (-0.8 * il <= dx <= 1.7 * il):
                            continue
                        st_ = getattr(e, "src_stem", None)
                        edges = [y0 if above else y0 + h]
                        if st_:
                            up = (y0 + h / 2.0) > (st_[1] + st_[2]) / 2.0
                            if above and up:
                                edges.append(st_[1])
                            if not above and not up:
                                edges.append(st_[2])
                            # [v9.60] 기둥 옆 가운데에서 시작하는 호(산타 루치아 14마디: 화음 기둥과 다음 화음 윗음 사이)
                            if left and up == above and st_[1] < py < st_[2] and -0.3 * il < px - st_[0] < 0.7 * il and span < 4.0 * il:
                                r.append((0.8 * il, e))
                                continue
                        dy = min((abs(((ed - py) if above else (py - ed)) - 0.3 * il)
                                  for k_, ed in enumerate(edges)
                                  if -0.9 * il <= ((ed - py) if above else (py - ed)) <= (1.7 if k_ else 0.95) * il),
                                 default=None)
                        if dy is None:
                            continue
                        r.append((dy + 0.4 * abs(dx - 0.4 * il), e))
                    return sorted(r, key=lambda q: q[0])
                la, lb = ends(gx1, gy1, True), ends(gx2, gy2, False)
                lb = [q for q in lb if not q[1].is_grace]
                best = None
                for sa, A in la:
                    for sb, B in lb:
                        if B.src_bbox[0] - A.src_bbox[0] < 0.8 * il:
                            continue
                        c = sa + sb + (0.8 * il if A.voice_no != B.voice_no else 0.0)
                        if best is None or c < best[0]:
                            best = (c, A, B)
                dxc = gx2 - gx1
                cyc = ((ym + ya) - 0.125 * (gy1 + gy2)) / 0.75
                curve = (gx1, gy1, gx1 + 0.25 * dxc, cyc, gx2 - 0.25 * dxc, cyc, gx2, gy2)
                if _dbg is not None:
                    _dbg.append((ms[0].number, sn, int(gx1), int(gy1), int(gx2), int(gy2), above, round(sag / il, 2),
                                 round(cover, 2), len(la), len(lb), best is not None))
                if best is None:
                    if la and not lb and x_end is not None and gx2 > x_end - 1.0 * il and span > 1.2 * il:
                        rights.append((sid, sn, above, la[0][1], curve))
                    elif lb and not la and gx1 < nx0 and lb[0][1] in first_last(sid, sn, False) and span > 0.9 * il:
                        lefts.append((sid, sn, above, lb[0][1], curve))
                    elif lb and not la and 0.9 * il < span < 4.0 * il and any(
                            b and abs(gx1 - b[0]) < 1.2 * il for b in bds):
                        # [v9.60] 볼타·도돌이표 바로 뒤에서 시작하는 반쪽 붙임줄(통일송 33마디) — 앞 음은 떨어져 있어 잇지 않고 그대로 그린다
                        m_ = next(q for q in ms if getattr(q, "_src_bounds", None) and abs(gx1 - q._src_bounds[0]) < 1.2 * il)
                        m_.nav = list(getattr(m_, "nav", None) or []) + [
                            {"kind": "src_arc", "x": float(gx1), "y": float(gy1), "symbol_only": True,
                             "rel": [float(v) for k_ in range(0, 8, 2) for v in (curve[k_] - gx1, curve[k_ + 1] - gy1)]}]
                        drawn.append(bez(curve))
                    continue
                _c0, A, B = best
                old = pairs.get((id(A), id(B)))
                if old is not None:
                    if getattr(old, "src_curve", None) is None and not getattr(old, "src_poly", None):
                        old.src_curve, old.src_above, old.above = curve, above, above
                        n_snap += 1
                        drawn.append(bez(curve))
                        continue
                    oc = getattr(old, "src_curve", None)
                    if oc is not None and any(o is not old and getattr(o, "src_curve", None) is not None
                                              and max(abs(u - v) for u, v in zip(o.src_curve, oc)) < 0.6 * il
                                              for o in score.arcs):
                        old.src_curve, old.src_above, old.above = curve, above, above   # 다른 호와 같은 곡선을 받은 것
                        n_snap += 1
                        continue
                    if not oc or (old.kind != "tie" and bool(getattr(old, "src_above", old.above)) == bool(above)):
                        continue                           # [v9.60] 이음줄도 위·아래로 둘이면 둘 다(산타 루치아 14마디)
                    # 같은 두 음에 위·아래 호가 따로 있다 — 원본대로 하나 더 그린다
                    arc = Arc(start=A, stop=B, kind="slur", above=above)
                    arc.src_above, arc.src_curve, arc.auto_added = above, curve, True
                    _mark_arc(arc)
                    score.arcs.append(arc)
                    n_new += 1
                    continue
                same = A.step == B.step and A.octave == B.octave and (A.alter or 0) == (B.alter or 0)
                between = [e for e in notes if A.src_bbox[0] + 0.5 * il < e.src_bbox[0] < B.src_bbox[0] - 0.5 * il
                           and e.voice_no == A.voice_no and not e.is_grace]
                kind = "tie" if same and not between and not A.is_grace else "slur"
                if kind == "tie" and (A.tie_start or B.tie_stop):
                    continue
                arc = Arc(start=A, stop=B, kind=kind, above=above)
                arc.src_above, arc.src_curve, arc.auto_added = above, curve, True
                _mark_arc(arc)
                score.arcs.append(arc)
                pairs[(id(A), id(B))] = arc
                im = np.zeros(reg.shape, np.uint8)
                cv2.polylines(im, [np.stack([xi, yi], 1).astype(np.int32)], False, 1, max(3, int(0.7 * il)))
                used |= im > 0
                n_new += 1
    # 줄 끝 반쪽 ↔ 다음 줄 머리 반쪽
    n_half = 0
    for sid, sn, above, A, curve in rights:
        k = sids.index(sid)
        if k + 1 >= len(sids):
            continue
        olda = next((a for a in score.arcs if a.start is A and getattr(a, "src_curve_a", None) is not None), None)
        if olda is not None:
            oc = olda.src_curve_a
            if min(oc[6], curve[6]) - max(oc[0], curve[0]) < 0.5 * (curve[6] - curve[0]):
                olda.src_curve_a, olda.src_above, olda.above = curve, above, above
                n_snap += 1                            # 엉뚱한 자리(글자)의 반쪽 곡선이 붙어 있던 것
            continue
        mate = next((q for q in lefts if q[0] == sids[k + 1] and q[1] == sn and q[2] == above), None)
        firsts = first_last(sids[k + 1], sn, False)
        if mate is None and not firsts:
            continue
        if mate is not None:
            B = mate[3]
            lefts.remove(mate)
        else:
            sm = [e for e in firsts if e.step == A.step and e.octave == A.octave]
            vs = [e for e in firsts if e.voice_no == A.voice_no] or firsts
            B = sm[0] if sm else (min if above else max)(vs, key=lambda e: e.src_bbox[1])
        old = pairs.get((id(A), id(B)))
        if old is not None:
            if getattr(old, "src_curve_a", None) is None:
                old.src_curve_a = curve
                if mate is not None and getattr(old, "src_curve_b", None) is None:
                    old.src_curve_b = mate[4]
                n_snap += 1
            continue
        same = A.step == B.step and A.octave == B.octave and (A.alter or 0) == (B.alter or 0)
        arc = Arc(start=A, stop=B, kind="tie" if same else "slur", above=above)
        arc.src_above, arc.src_curve_a, arc.auto_added = above, curve, True
        if mate is not None:
            arc.src_curve_b = mate[4]
        else:
            arc.no_half_b = True
        _mark_arc(arc)
        score.arcs.append(arc)
        pairs[(id(A), id(B))] = arc
        n_half += 1
    for sid, sn, above, B, curve in lefts:                 # 줄 머리 반쪽만 있는 것
        k = sids.index(sid)
        if k == 0:
            continue
        lasts = first_last(sids[k - 1], sn, True)
        hit = next((a for a in score.arcs if a.stop is B and a.start in lasts), None)
        if hit is not None:
            if getattr(hit, "src_curve_b", None) is None:
                hit.src_curve_b = curve
                hit.no_half_b = False
                n_snap += 1
            continue
        if not lasts:
            continue
        sm = [e for e in lasts if e.step == B.step and e.octave == B.octave]
        A = sm[0] if sm else (min if above else max)(lasts, key=lambda e: e.src_bbox[1])
        same = bool(sm) and (A.alter or 0) == (B.alter or 0)
        arc = Arc(start=A, stop=B, kind="tie" if same else "slur", above=above)
        arc.src_above, arc.src_curve_b, arc.no_half_a, arc.auto_added = above, curve, True, True
        _mark_arc(arc)
        score.arcs.append(arc)
        n_half += 1
    out = []
    if n_new or n_half:
        out.append("원본에 남은 호 모양 선에서 붙임줄·이음줄을 찾아 넣었습니다: "
                   + " · ".join(t for t in (f"{n_new}개" if n_new else "", f"줄을 넘는 반쪽 {n_half}개" if n_half else "") if t))
    if n_snap:
        out.append(f"이미 읽힌 붙임줄·이음줄 {n_snap}개를 원본 곡선에 맞췄습니다")
    return out


def _mark_arc(arc):
    if arc.kind == "tie":
        arc.start.tie_start = arc.stop.tie_stop = True
    else:
        arc.start.slur_start = arc.stop.slur_stop = True


def recover_accents_fit(score, gray, staff_groups, _dbg=None):
    """[v9.02] 오선에 걸친 악센트, 음 아래 악센트, 기둥 끝에서 멀리(오선 밖) 적힌 악센트를 두 획 맞춤으로 찾는다.
    recover_accents는 음 위쪽의 '혼자 떨어진 덩어리'만 봐서, 오선 줄에 닿으면 덩어리가 사라지거나 이어져 놓쳤다
    (성가 023·231·289·324·327번). 여기서는 덩어리로 나누지 않고 '>' 두 획을 따라 잉크가 있고(95% 이상), 두 획 사이와
    바깥 둘레는 비어 있는지(오선 줄은 빼고 잰다) 자리·크기를 바꿔 가며 확인한다. 반환: 알림 문구 목록."""
    if gray is None:
        return []
    H, W = gray.shape[:2]
    ink = (gray < 140).astype(np.uint8)
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        notes_all = [e for e in m.elements if e.kind == "note" and e.src_bbox]
        have = []                                          # 이미 있는 악센트 자리
        for e in notes_all:
            for a in e.articulations or []:
                if isinstance(a, dict) and a.get("kind") in ("accent", "marcato"):
                    have.append((e, bool(a.get("above", True)), a.get("dx"), a.get("dy")))
        slots = {}
        for e in notes_all:
            if e.is_grace or e.staff_no - 1 >= len(grp):
                continue
            cg = getattr(e, "chord_group", -1)
            slots.setdefault((e.staff_no, e.voice_no, cg) if cg not in (-1, None) else id(e), []).append(e)
        for g in slots.values():
            ys = grp[g[0].staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            if il < 8:
                continue
            lines = np.zeros(H, bool)
            lt = max(1, int(round(0.1 * il)))
            for ly in ys:
                lines[max(0, int(round(ly)) - lt):int(round(ly)) + lt + 1] = True
            for above in (True, False):
                e = min(g, key=lambda q: q.src_bbox[1]) if above else max(g, key=lambda q: q.src_bbox[1])
                x, y, w, h = e.src_bbox
                cx, cy = x + w / 2.0, y + h / 2.0
                near = [q for q in have if q[0].staff_no == e.staff_no
                        and abs(q[0].src_bbox[0] + q[0].src_bbox[2] / 2.0 - cx) < 0.8 * il]
                if any(q[0] in g or q[1] == above for q in near):
                    continue
                st_ = getattr(e, "src_stem", None)
                if above:
                    tip = min(y, st_[1]) if st_ else y
                    y_lo, y_hi = min(tip, ys[0]) - 2.4 * il, y - 0.35 * il
                else:
                    tip = max(y + h, st_[2]) if st_ else y + h
                    y_lo, y_hi = y + h + 0.35 * il, max(tip, ys[4]) + 2.4 * il
                pad = int(1.3 * il)
                xa, xb = int(cx - 0.7 * il) - pad, int(cx + 0.7 * il) + pad
                ya, yb = int(y_lo) - pad, int(y_hi) + pad
                if xa < 0 or xb >= W or ya < 0 or yb >= H or yb - ya <= 2 * pad + 2:
                    continue
                reg = ink[ya:yb, xa:xb]
                fat = cv2.dilate(reg, np.ones((3, 1), np.uint8)).astype(np.float32)
                free = reg.copy()
                free[lines[ya:yb], :] = 0                  # 빈 곳을 잴 때 오선 줄은 뺀다
                free = free.astype(np.float32)
                best = None
                for fw in (1.05, 1.2, 1.35, 1.5):
                    for fh in (0.7, 0.85, 1.0):
                        hw_, hh_ = fw * il / 2.0, fh * il / 2.0
                        kr = 2 * pad + 1

                        def ker(pts):
                            k_ = np.zeros((kr, kr), np.float32)
                            for px, py in pts:
                                k_[int(round(pad + py)), int(round(pad + px))] = 1
                            return k_ / max(1.0, k_.sum())
                        ts = np.linspace(0.04, 0.96, max(8, int(1.5 * hw_)))
                        up_ = [(-hw_ + 2 * hw_ * t, -hh_ * (1 - t)) for t in ts]
                        dn_ = [(px, -py) for px, py in up_]
                        gap = 0.24 * il
                        void = [(px, py - gap) for px, py in up_] + [(px, py + gap) for px, py in dn_]
                        void += [(-hw_ + 2 * hw_ * t, 0.0) for t in np.linspace(0.0, 0.45, 8)]
                        void += [(-hw_ - 0.2 * il, q * hh_) for q in np.linspace(-1, 1, 7)]
                        void += [(hw_ + 0.25 * il, q * il) for q in np.linspace(-0.3, 0.3, 5)]
                        f = lambda im, pts: cv2.filter2D(im, -1, ker(pts), borderType=cv2.BORDER_CONSTANT)[
                            pad:-pad, pad:-pad]
                        a_ = f(fat, up_)                  # [v10.20] 윗획부터 — 맞는 곳이 없으면 나머지는 재지 않는다(결과는 같고 빠르다)
                        if a_.size == 0 or a_.max() < 0.95:
                            continue
                        ok = np.minimum(a_, f(fat, dn_))
                        if ok.max() < 0.95:
                            continue
                        v_ = f(free, void)
                        val = np.where((ok >= 0.95) & (v_ <= 0.05), ok - v_, -1.0)
                        if val.size == 0:
                            continue
                        iy, ix = np.unravel_index(int(val.argmax()), val.shape)
                        if val[iy, ix] > 0 and (best is None or val[iy, ix] > best[0]):
                            best = (float(val[iy, ix]), xa + pad + ix, ya + pad + iy, fw, fh)
                if best is None:
                    continue
                gx, gy = best[1], best[2]
                if _dbg is not None:
                    _dbg.append((m.number, above, gx, gy, round(best[0], 2), best[3], best[4]))
                if any(q[2] is not None and q[3] is not None
                       and abs(q[0].src_bbox[0] + q[0].src_bbox[2] / 2.0 + q[2] - gx) < 0.8 * il
                       and abs(q[0].src_bbox[1] + q[0].src_bbox[3] / 2.0 + q[3] - gy) < 0.8 * il for q in have):
                    continue                               # 이미 다른 음에 붙은 같은 악센트
                e.articulations = list(e.articulations or []) + [
                    {"kind": "accent", "above": above, "dx": float(gx - cx), "dy": float(gy - cy)}]
                have.append((e, above, float(gx - cx), float(gy - cy)))
                out.append(m.number)
                break
    return [f"오선에 걸치거나 음 아래 있는 악센트(>) {len(out)}개를 원본에서 찾아 넣었습니다: "
            + ", ".join(str(n) for n in sorted(set(out))[:10]) + "마디"] if out else []


def fix_pitch_by_ink(score, gray, staff_groups):
    """[v9.02] 꽉 찬 음표 머리의 실제 높이를 원본에서 재서, 적힌 음과 꼭 한 칸(2도) 다르면 원본대로 고친다.
    Audiveris가 덧줄에 걸린 머리를 한 칸 위로 읽는 일이 있다(나비야 3·7·15마디 도→레). 박은 맞으므로 검산으로는
    드러나지 않는다. _repitch_by_ink는 특정 상황에서만 불렸다 — 여기서는 모든 꽉 찬 머리를 확인한다. 반환: 알림 문구."""
    if gray is None:
        return []
    from score.model import _alter_map
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        by = {}
        for e in m.elements:
            if e.kind == "note" and e.src_bbox and e.staff_no - 1 < len(grp):
                by.setdefault(e.staff_no, []).append(e)
        for sn, ns in by.items():
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            if il < 8:
                continue
            # 음자리표 = 같은 보표·같은 줄 음들의 (음이름 − 자리) 가운뎃값
            offs = []
            for q in score.measures:
                if q.system == m.system and abs(q.number - m.number) <= 2:
                    for o in q.elements:
                        if o.kind == "note" and o.src_bbox and o.staff_no == sn:
                            offs.append(o.octave * 7 + _STEP.index(o.step)
                                        - (ys[4] - (o.src_bbox[1] + o.src_bbox[3] / 2.0)) / (il / 2.0))
            if len(offs) < 4:
                continue
            offs.sort()
            base = int(round(offs[len(offs) // 2]))
            for e in ns:
                if e.is_grace or e.duration_base in (1, 2) or getattr(e, "chord_group", -1) not in (-1, None):
                    continue
                x0, y0, w, h = e.src_bbox
                if any(o is not e and abs(o.src_bbox[0] - x0) < 1.3 * il and abs(o.src_bbox[1] - y0) < 1.6 * il
                       for o in ns):
                    continue                               # 붙어 있는 다른 머리
                xa, xb = int(max(0, x0 - 0.3 * il)), int(min(W, x0 + w + 0.3 * il))
                ya, yb = int(max(0, y0 - 0.9 * il)), int(min(H, y0 + h + 0.9 * il))
                reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                              (max(3, int(0.7 * il)) | 1, max(3, int(0.55 * il)) | 1))
                body = cv2.erode(reg, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                n, _lab, stt, cen = _ccs(body, 8)
                if n != 2 or stt[1][4] < 3 or stt[1][3] > 0.6 * il or stt[1][2] > 0.9 * il:
                    continue                               # 몸통이 꼭 하나이고 머리 크기일 때만
                pos = (ys[4] - (ya + float(cen[1][1]))) / (il / 2.0)
                if abs(pos - round(pos)) > 0.3:
                    continue
                dia = int(round(pos)) + base
                cur = e.octave * 7 + _STEP.index(e.step)
                if abs(dia - cur) != 1:
                    continue
                old = e.step
                if e.accidental:
                    continue                               # 임시표가 붙은 음은 건드리지 않는다
                e.step, e.octave = _STEP[dia % 7], dia // 7
                e.alter = _alter_map(score.key_at(m.number)).get(e.step, 0)
                e.src_bbox = (x0, int(round(ya + float(cen[1][1]) - h / 2.0)), w, h)
                for a in getattr(score, "arcs", []) or []:
                    if (a.start is e or a.stop is e) and a.kind == "tie" and a.start.step != a.stop.step:
                        a.kind = "slur"
                        a.start.tie_start = a.stop.tie_stop = False
                        a.start.slur_start = a.stop.slur_stop = True
                out.append(f"{m.number}마디 {old}→{e.step}")
    return ["원본의 머리 높이에 맞춰 음높이를 고쳤습니다: " + ", ".join(out[:10])] if out else []


def recover_articulations_by_template(score, gray, staff_groups):
    """[v7.94] 같은 마디·보표의 다른 음에 붙은 악센트(테누토·스타카토 등) 그림을 원본에서 오려 본보기로 삼아,
    그 기호가 없는 음 위(또는 아래)에 같은 그림이 있는지 찾아 붙인다 — Audiveris가 한 줄로 늘어선 악센트 중
    몇 개만 읽은 경우(통일비빔밥 25마디: 6개 중 위 보표 5개·아래 보표 1개만 읽음).
    본보기와 닮은 정도(정규화 상관) 0.75 이상, 같은 높이 줄(본보기와 같은 y) 또는 머리에서 같은 거리 두 곳을 본다."""
    import cv2
    import numpy as np
    H, W = gray.shape[:2]
    n_add = 0
    ms = sorted(score.measures, key=lambda q: q.number)
    for m in ms:
        grp = (staff_groups or {}).get(m.system) or []
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            # 본보기: 같은 줄 앞뒤 마디까지 그 보표 음의 기호
            near_ms = [q for q in ms if q.system == m.system and abs(q.number - m.number) <= 1]
            refs = {}
            for q in near_ms:
                for e in q.elements:
                    if e.kind != "note" or e.staff_no != sn or not e.src_bbox:
                        continue
                    for a in e.articulations or []:
                        if a.get("kind") in ("accent", "tenuto", "staccato", "marcato") and a.get("dy") is not None:
                            hx = e.src_bbox[0] + e.src_bbox[2] / 2.0
                            hy = e.src_bbox[1] + e.src_bbox[3] / 2.0
                            refs.setdefault((a["kind"], bool(a["above"])), []).append((hx + a.get("dx", 0.0),
                                                                                       hy + a["dy"], a["dy"]))
            if not refs:
                continue
            notes = [e for e in m.elements if e.kind == "note" and e.staff_no == sn and e.src_bbox and not e.is_grace]
            slots = {}
            for e in notes:
                slots.setdefault(e.chord_group if e.chord_group != -1 else id(e), []).append(e)
            for (kind, above), pts in refs.items():
                hw, hh = int(0.9 * il), int(0.75 * il) if kind != "tenuto" else int(0.35 * il)
                tpls = []
                for (tx, ty, _dy) in pts[:4]:
                    x0, y0 = int(tx - hw), int(ty - hh)
                    if x0 < 0 or y0 < 0 or x0 + 2 * hw > W or y0 + 2 * hh > H:
                        continue
                    t_ = gray[y0:y0 + 2 * hh, x0:x0 + 2 * hw].astype(np.float32)
                    if (t_ < 140).mean() > 0.05:
                        tpls.append(t_)
                if not tpls:
                    continue
                rows = sorted({round(p[1]) for p in pts})
                dys = sorted({round(p[2]) for p in pts})
                for g in slots.values():
                    gx = g[0].src_bbox[0]
                    col = [e for e in notes if abs(e.src_bbox[0] - gx) <= 0.6 * il]   # 같은 자리 다른 성부 음까지
                    if any(a.get("kind") == kind and bool(a.get("above")) == above
                           for e in col for a in (e.articulations or [])):
                        continue
                    tgt = min(g, key=lambda e: e.src_bbox[1]) if above else max(g, key=lambda e: e.src_bbox[1])
                    hx = tgt.src_bbox[0] + tgt.src_bbox[2] / 2.0
                    hy = tgt.src_bbox[1] + tgt.src_bbox[3] / 2.0
                    best = (0.0, None)
                    for cy in [float(r) for r in rows] + [hy + d for d in dys]:
                        if above and cy > hy - 0.8 * il or (not above and cy < hy + 0.8 * il):
                            continue
                        sx0, sy0 = int(hx - hw - 0.5 * il), int(cy - hh - 0.6 * il)
                        sx1, sy1 = int(hx + hw + 0.5 * il), int(cy + hh + 0.6 * il)
                        if sx0 < 0 or sy0 < 0 or sx1 > W or sy1 > H:
                            continue
                        win = gray[sy0:sy1, sx0:sx1].astype(np.float32)
                        for t_ in tpls:
                            if win.shape[0] < t_.shape[0] or win.shape[1] < t_.shape[1]:
                                continue
                            r = cv2.matchTemplate(win, t_, cv2.TM_CCOEFF_NORMED)
                            _mn, mx, _l, loc = cv2.minMaxLoc(r)
                            if mx > best[0]:
                                best = (mx, (sx0 + loc[0] + hw, sy0 + loc[1] + hh))
                    if best[0] >= 0.75 and best[1] is not None:
                        ax, ay = best[1]
                        tgt.articulations = list(tgt.articulations or []) + [
                            {"kind": kind, "above": above, "dx": ax - hx, "dy": ay - hy}]
                        n_add += 1
    return [f"한 줄로 늘어선 악센트 등 놓친 기호 {n_add}개를 같은 그림으로 찾아 붙였습니다"] if n_add else []


def detect_tail_final(score, gray, staff_groups, barlines):
    """[v3.90] 줄의 마지막 마디선(도돌이 끝 등) 뒤로 오선이 조금 더 이어지고 굵은 마침 세로줄로 끝나는 경우
    (성가 127번: 도돌이 끝 뒤에 빈 오선 토막 + 마침줄 — Audiveris는 도돌이 끝까지만 보표로 본다).
    score.tail_final = {줄 번호: 굵은 줄 가운데 x(원본 좌표)} 로 적어 두면 오선과 마침줄을 거기까지 그린다."""
    H, W = gray.shape[:2]
    out = {}
    for sid, grp in (staff_groups or {}).items():
        bl = sorted((barlines or {}).get(sid, []))
        if not bl or not grp:
            continue
        ys = grp[0]
        yb_ = grp[-1][4]
        il = (ys[4] - ys[0]) / 4.0
        xb = int(bl[-1])
        xa, xe = int(xb + 0.8 * il), int(min(W, xb + 16 * il))      # [v4.00] 9 → 16칸(성가 70번: 10.6칸)
        if xe - xa < il:
            continue
        y0, y1 = int(ys[0]), int(yb_)
        col = (gray[y0:y1, xa:xe] < 140).mean(axis=0)
        thick = [i for i, v in enumerate(col) if v > 0.93]
        if not thick:
            continue
        # 가장 오른쪽 굵은 토막
        end = thick[-1]
        start = end
        while start - 1 in thick:
            start -= 1
        if end - start + 1 < 0.25 * il or end - start + 1 > 1.2 * il:
            continue
        xs_, xe_ = xa + start, xa + end
        # 그 사이 오선이 이어져 있고(윗줄), 칸에는 아무것도 없어야 한다(음표가 있으면 못 읽은 마디 — 건드리지 않음)
        top = (gray[max(0, y0 - 2):y0 + 3, xb:xs_] < 140).any(axis=0).mean() if xs_ > xb else 0
        gap = gray[int(ys[0] + 0.3 * il):int(ys[0] + 0.7 * il), int(xb + 0.8 * il):max(int(xb + 0.8 * il) + 1, xs_ - int(0.8 * il))]
        if top < 0.95 or (gap.size and (gap < 140).mean() > 0.03):
            continue
        out[sid] = (xs_ + xe_) / 2.0
    score.tail_final = out
    # [v6.72] 곡 마지막 마디의 오른쪽 세로줄을 '보통'으로 읽었지만 원본은 굵은 마침줄(성가 310: 도돌이 끝 뒤 빈 마디)
    try:
        last = max(score.measures, key=lambda q: q.number)
        bl = sorted((barlines or {}).get(last.system, []))
        grp = (staff_groups or {}).get(last.system) or []
        if last.end_barline == "normal" and bl and grp and last.system not in out:
            ys = grp[0]
            il = (ys[4] - ys[0]) / 4.0
            xb = int(bl[-1])
            xa, xe = int(max(0, xb - 1.5 * il)), int(min(W, xb + 1.5 * il))
            col = (gray[int(ys[0]):int(grp[-1][4]), xa:xe] < 140).mean(axis=0)
            runs, i = [], 0
            while i < len(col):
                if col[i] > 0.93:
                    j = i
                    while j + 1 < len(col) and col[j + 1] > 0.93:
                        j += 1
                    runs.append(j - i + 1)
                    i = j + 1
                else:
                    i += 1
            if any(0.3 * il <= r <= 1.2 * il for r in runs):
                last.end_barline = "final"
    except Exception:
        pass
    return out


def recover_voice_rests(score, gray, staff_groups):
    """[v7.70] 다른 성부가 쉬는 자리의 온쉼표·2분쉼표(검은 네모)를 Audiveris가 못 읽은 것을 넣는다(옹헤야 2·5·9·14·15·18,
    오 내 사랑 6·9·27·29 — 메기고 받는 노래에서 한 성부가 한 마디 쉼). 오선 줄을 뺀 잉크에서 1~1.7칸 폭·0.3~0.7칸
    높이의 꽉 찬 네모를 찾고, 위가 줄에 붙어 매달리면 온쉼표, 아래가 줄에 붙어 얹히면 2분쉼표로 본다. 그 자리에 이미
    요소가 있으면 건너뛰고, 넣은 뒤 마디가 '맞음'일 때만 둔다(새 성부 번호). 반환: 알림 문구 목록."""
    from score import editing as ed
    from score.model import Element
    H, W = gray.shape[:2]
    done = []
    for m in score.measures:
        if getattr(m, "source_as_is", False):
            continue
        b = getattr(m, "_src_bounds", None)
        grp = (staff_groups or {}).get(m.system) or []
        if not b or not grp or b[1] >= 10 ** 8:
            continue
        cap = ed._capacity_of(score, m)
        if ed.measure_status(m, cap) != "ok":
            continue
        for sn, ys in enumerate(grp, start=1):
            il = (ys[4] - ys[0]) / 4.0
            if il <= 2:
                continue
            xa, xb = int(max(0, b[0] + 0.5 * il)), int(min(W, b[1] - 0.3 * il))
            ya, yb = int(max(0, ys[0] - 2.6 * il)), int(min(H, ys[4] + 2.6 * il))
            if xb - xa < 2 * il:
                continue
            ink = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            kl = max(5, int(2.4 * il))
            lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kl, 1)))
            body = cv2.subtract(ink, lines)
            body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
            n, _lab, st, _c = cv2.connectedComponentsWithStats(body, 8)
            line_ys = [ys[0] - 2 * il, ys[0] - il] + list(ys) + [ys[4] + il, ys[4] + 2 * il]
            for k in range(1, n):
                x_, y_, w_, h_, a_ = st[k]
                if not (0.9 * il <= w_ <= 1.75 * il and 0.25 * il <= h_ <= 0.7 * il and a_ >= 0.8 * w_ * h_):
                    continue
                X0, Y0 = xa + x_, ya + y_
                X1, Y1 = X0 + w_, Y0 + h_
                if any(e.src_bbox and e.staff_no == sn and e.src_bbox[0] < X1 + 0.3 * il
                       and X0 - 0.3 * il < e.src_bbox[0] + e.src_bbox[2]
                       and e.src_bbox[1] < Y1 + 0.3 * il and Y0 - 0.3 * il < e.src_bbox[1] + e.src_bbox[3]
                       for e in m.elements):
                    continue
                top_on = min(abs(Y0 - ly) for ly in line_ys) <= 0.22 * il
                bot_on = min(abs(Y1 - ly) for ly in line_ys) <= 0.22 * il
                if top_on == bot_on:
                    continue
                base = 1 if top_on else 2
                if base == 1 and any(getattr(e, "auto_added", False) and e.kind == "rest" and e.staff_no == sn
                                     for e in m.elements):
                    continue                                   # 온쉼표는 한 보표에 하나만
                used = {e.voice_no for e in m.elements if e.staff_no == sn}
                vo = max(used | {1}) + 1
                el = Element(kind="rest", duration_base=base, dotted=False, src_bbox=(X0, Y0, w_, h_), src_x=X0,
                             staff_no=sn, voice_no=vo, synthetic=False)    # 원본 잉크 자리 그대로 그리게
                el.auto_added = True
                m.elements.append(el)
                if ed.measure_status(m, cap) != "ok" or ed._same_stem_lone_conflict(m, cap):
                    m.elements.remove(el)
                    continue
                m.elements.sort(key=lambda e: (e.src_x, e.staff_no))
                done.append(f"{m.number}마디")
    return ([f"Audiveris가 읽지 못한 다른 성부의 쉼표를 원본에서 찾아 넣었습니다: {', '.join(done)}"] if done else [])


def fill_empty_measures(score, gray, staff_groups):
    """[v6.50] 음표가 하나도 없는 마디(Audiveris가 마디선만 읽음 — 성가 504-1·463·428의 줄 끝 온음표 마디)에서
    기둥 없는 빈 머리(온음표)를 찾아 넣는다. 오선을 지운 뒤 머리 크기(가로 1.1~2.1칸, 세로 0.6~1.35칸, 위아래로
    붙은 화음은 세로 2.7칸까지)의 속 빈 덩어리만. 마디 용량이 4박일 때 온음표로, 3박이면 점2분으로 넣고,
    그 밖이면 넣지 않는다. 반환: 알림 문구 목록."""
    from score import editing as ed
    from score.model import Element, _alter_map
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    H, W = gray.shape[:2]
    done = []
    # [v6.52] 도돌이표(굵은 줄 + 가는 줄 + 점)가 마디선 둘로 읽혀 생긴 아주 좁은 빈 마디는 지운다(성가 463 6마디)
    for m in list(score.measures):
        b = getattr(m, "_src_bounds", None)
        grp = (staff_groups or {}).get(m.system) or []
        if not b or not grp or b[1] >= 10 ** 8:
            continue
        il0 = (grp[0][4] - grp[0][0]) / 4.0
        # [v7.60] 좁은 마디에 쉼표만 있고 그 쉼표가 오선에서 3.5칸 넘게 떨어져 있으면(앞 줄 가사 글자를 쉼표로 읽음 —
        # 라쿠카라차 17마디: 줄 머리 도돌이 시작줄 앞의 좁은 틈) 그 쉼표는 버린다
        if m.elements and il0 > 2 and b[1] - b[0] < 3.0 * il0 and all(
                e.kind == "rest" and e.src_bbox and all(
                    (e.src_bbox[1] + e.src_bbox[3] / 2.0) < ys_[0] - 3.5 * il0
                    or (e.src_bbox[1] + e.src_bbox[3] / 2.0) > ys_[4] + 3.5 * il0 for ys_ in grp)
                for e in m.elements):
            m.elements = []
        if m.elements:
            continue
        if il0 > 2 and b[1] - b[0] < 3.0 * il0:
            idx = score.measures.index(m)
            prv = score.measures[idx - 1] if idx > 0 else None
            if prv is not None and m.end_barline and m.end_barline != "normal":
                prv.end_barline = m.end_barline
            score.measures.remove(m)
            for q in score.measures[idx:]:
                q.number -= 1
            for bl in getattr(score, "ink_blobs", None) or []:
                if isinstance(bl.get("measure"), int) and bl["measure"] > m.number:
                    bl["measure"] -= 1
    for m in score.measures:
        if any(e.kind in ("note", "rest") for e in m.elements):
            continue
        b = getattr(m, "_src_bounds", None)
        grp = (staff_groups or {}).get(m.system) or []
        if not b or not grp or b[1] >= 10 ** 8:
            continue
        added = []
        for sn, ys in enumerate(grp, start=1):
            il = (ys[4] - ys[0]) / 4.0
            if il <= 2:
                continue
            xa, xb = int(max(0, b[0] + 0.6 * il)), int(min(W, b[1] - 0.4 * il))
            ya, yb = int(max(0, ys[0] - 3.2 * il)), int(min(H, ys[4] + 3.2 * il))
            if xb - xa < 2 * il or yb - ya < 4 * il:
                continue
            ink = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            klen = max(5, int(2.2 * il))
            lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
            vlen = max(5, int(1.8 * il))
            stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vlen)))
            body = ink & (1 - lines) & (1 - stems)
            ck = max(3, int(0.3 * il)) | 1          # 오선이 지나가며 끊은 고리를 다시 잇는다
            body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, ck)))
            n, lab, st, _c = _ccs(body, 8)
            for j in range(1, n):
                x, y, w, h, area = st[j]
                if not (0.85 * il <= w <= 2.1 * il and 0.6 * il <= h <= 2.7 * il):
                    # [v6.52] 붙임줄·이음줄이 머리에 붙어 덩어리가 커진 경우(성가 330·428: 줄 끝 온음표 + 붙임줄) —
                    # 덩어리 안의 '구멍'을 머리로 본다
                    if w > 8 * il or h > 3.5 * il or w < 0.85 * il:
                        continue
                    comp = (lab[y:y + h, x:x + w] == j).astype(np.uint8)
                    cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    for ci, hh in enumerate(hier[0] if hier is not None else []):
                        if hh[3] < 0:
                            continue
                        hx, hy, hw, hh_ = cv2.boundingRect(cnts[ci])
                        if not (0.25 * il <= hw <= 1.0 * il and 0.18 * il <= hh_ <= 0.9 * il and hw >= 0.8 * hh_):
                            continue
                        cx_, cy_ = x + hx + hw / 2.0, y + hy + hh_ / 2.0
                        if ya + cy_ < ys[0] - 2.3 * il or ya + cy_ > ys[4] + 2.3 * il:
                            continue
                        rx0, rx1 = int(max(0, cx_ - 0.75 * il)), int(min(ink.shape[1], cx_ + 0.75 * il))
                        ry0, ry1 = int(max(0, cy_ - 0.5 * il)), int(min(ink.shape[0], cy_ + 0.5 * il))
                        ring = body[ry0:ry1, rx0:rx1]
                        if ring.size == 0 or ring.mean() < 0.35:
                            continue
                        sx0, sx1 = max(0, rx0 - int(0.2 * il)), min(stems.shape[1], rx1 + int(0.2 * il))
                        has_stem = bool(stems[max(0, ry0 - int(0.3 * il)):ry1 + int(0.3 * il), sx0:sx1].any())
                        cl = staff_clefs.get(m.system) or []
                        clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
                        steps = int(round((ya + cy_ - ys[0]) / (il / 2.0)))
                        dia = _DIA_TOP.get(clef, 38) - steps
                        step, octave = _STEP[dia % 7], dia // 7
                        el = Element(kind="note", duration_base=2 if has_stem else 1, dotted=False, step=step,
                                     octave=octave, alter=_alter_map(score.key_at(m.number)).get(step, 0),
                                     src_bbox=(xa + rx0, ya + cy_ - 0.5 * il, rx1 - rx0, il), src_x=xa + rx0,
                                     staff_no=sn, voice_no=1, synthetic=True)
                        el.auto_added = True
                        added.append(el)
                    continue
                if area > 0.72 * w * h:                # 속이 찬 덩어리(검은 머리·글자)는 아니다
                    continue
                k = 1 if h <= 1.35 * il else 2
                if w < 1.15 * (h / k):                  # 머리는 옆으로 길쭉하다(코드 글자 'A'·숫자는 세로로 김)
                    continue
                cy0 = ya + y + h / 2.0
                if cy0 < ys[0] - 2.3 * il or cy0 > ys[4] + 2.3 * il:   # 덧줄 두세 개 밖은 글자 자리
                    continue
                # 속 빈 고리: 덩어리 안에 닫힌 구멍이 있어야 한다
                comp = (lab[y:y + h, x:x + w] == j).astype(np.uint8)
                cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                holes = sum(1 for hh in (hier[0] if hier is not None else []) if hh[3] >= 0)
                if holes < k:
                    continue
                cys = [ya + y + h / 2.0] if k == 1 else [ya + y + 0.48 * il, ya + y + h - 0.48 * il]
                # 기둥이 머리에 닿아 있으면 2분음표, 없으면 온음표 · 머리 오른쪽 점이면 점음표
                sx0, sx1 = max(0, x - int(0.35 * il)), min(stems.shape[1], x + w + int(0.35 * il))
                has_stem = bool(stems[max(0, y - int(0.3 * il)):y + h + int(0.3 * il), sx0:sx1].any())
                base = 2 if has_stem else 1
                dx0, dx1 = x + w + 1, min(ink.shape[1], x + w + int(1.0 * il))
                dpart = (body[max(0, y - int(0.4 * il)):y + h, dx0:dx1] > 0).astype(np.uint8)
                nd, _l2, sd, _c2 = _ccs(dpart, 8)
                dotted = any(0.15 * il <= sd[q][2] <= 0.6 * il and 0.15 * il <= sd[q][3] <= 0.6 * il
                             for q in range(1, nd))
                cl = staff_clefs.get(m.system) or []
                clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
                for cy in cys:
                    steps = int(round((cy - ys[0]) / (il / 2.0)))
                    dia = _DIA_TOP.get(clef, 38) - steps
                    step, octave = _STEP[dia % 7], dia // 7
                    el = Element(kind="note", duration_base=base, dotted=dotted, step=step, octave=octave,
                                 alter=_alter_map(score.key_at(m.number)).get(step, 0),
                                 src_bbox=(xa + x, cy - 0.5 * il, w, il), src_x=xa + x, staff_no=sn,
                                 voice_no=1, synthetic=True)
                    el.auto_added = True
                    added.append(el)
        if not added:
            # 원본도 비어 있으면(겹세로줄 뒤 빈 칸 — 성가 364·473) 틀린 마디가 아니다: blank 표시
            ink_px, area_il = 0, 0.0
            for sn, ys in enumerate(grp, start=1):
                il = (ys[4] - ys[0]) / 4.0
                xa, xb = int(max(0, b[0] + 0.5 * il)), int(min(W, b[1] - 0.5 * il))
                ya, yb = int(max(0, ys[0] - 2.0 * il)), int(min(H, ys[4] + 2.0 * il))
                if xb - xa < 2 or yb - ya < 2:
                    continue
                ink = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                                         cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(2.2 * il)), 1)))
                # [v6.72] 보표 높이를 다 덮는 세로줄(Audiveris가 놓친 끝세로줄 — 성가 310 7마디)도 빼고 센다
                vbars = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                                         cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, int(3.6 * il)))))
                ink_px += int((ink & (1 - lines) & (1 - vbars)).sum())
                area_il = max(area_il, il * il)
            if area_il and ink_px < 0.6 * area_il:
                m.blank = True
                continue
            # 머리가 없으면 온마디 쉼표(둘째 줄에 매달린 검은 네모) 또는 여러 마디 쉼표(가운데 굵은 막대)를 찾는다
            for sn, ys in enumerate(grp, start=1):
                il = (ys[4] - ys[0]) / 4.0
                if il <= 2:
                    continue
                xa, xb = int(max(0, b[0] + 0.4 * il)), int(min(W, b[1] - 0.4 * il))
                ya, yb = int(max(0, ys[0])), int(min(H, ys[4]))
                if xb - xa < 1.5 * il or yb <= ya:
                    continue
                ink = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                klen = max(5, int(1.6 * il))
                er = cv2.erode(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(3, int(0.3 * il)))))
                n, lab, st, _c = _ccs(er, 8)
                hit = None
                for j in range(1, n):
                    x, y, w, h, area = st[j]
                    cy = ya + y + h / 2.0
                    if 0.8 * il <= w <= 1.8 * il and 0.15 * il <= h <= 0.6 * il and ys[0] + 0.9 * il <= cy <= ys[2]:
                        hit = ("whole", xa + x, ys[1], w)
                    elif w >= 2.8 * il and 0.2 * il <= h <= 0.9 * il and ys[1] < cy < ys[3]:
                        hit = ("multi", xa + x, ys[2], w)
                if hit:
                    el = Element(kind="rest", duration_base=1, dotted=False, src_bbox=(hit[1], hit[2], hit[3], 0.5 * il),
                                 src_x=hit[1], staff_no=sn, voice_no=1, synthetic=True)
                    el.auto_added = True
                    m.elements.append(el)
                    done.append(f"{m.number}마디 " + ("온쉼표" if hit[0] == "whole" else "여러 마디 쉼표(1마디로)"))
            continue
        # 같은 보표의 머리들은 한 화음
        by_sn = {}
        for el in added:
            by_sn.setdefault(el.staff_no, []).append(el)
        cg = max([e.chord_group for e in m.elements if getattr(e, "chord_group", None) is not None] + [0])
        for sn, els in by_sn.items():
            if len(els) > 1:
                cg += 1
                x0 = min(e.src_x for e in els)
                for e in els:
                    e.chord_group = cg
                    e.src_x = x0
        m.elements.extend(added)
        if ed.validate(score).get(m.number, ("",))[0] not in ("ok", "anacrusis", "time_change") \
                and any(e.dotted for e in added):
            for e in added:                             # [v6.72] 붙임줄 조각을 점으로 본 경우(성가 463 4·6마디)
                e.dotted = False
        if ed.validate(score).get(m.number, ("",))[0] in ("ok", "anacrusis", "time_change"):
            done.append(f"{m.number}마디 " + "+".join(f"{e.step}{e.octave}" for e in added))
        else:
            for e in added:
                m.elements.remove(e)
    return ([f"Audiveris가 읽지 못한 빈 마디의 온음표·쉼표를 원본에서 찾아 넣었습니다: {', '.join(done)}"]
            if done else [])


def promote_heads_under_lyrics(score, blobs, gray, staff_groups):
    """[v7.22] 가사 글자와 겹친 음표 머리 되살리기(성가 191번 8마디: 덧줄 위 빈 머리 C4를 가사 '에'의 세로획 둘이 꿰뚫어
    머리·기둥·글자가 한 덩어리가 됨 — Audiveris는 머리도 기둥도 덧줄도 내놓지 않았고, 우리 잉크 확인도 머리 모양이 아니라
    '기타'로 둠. 16마디의 같은 자리 '는'은 가로획만 지나가 머리가 살아 있어 읽혔다).
    '부족'하고 한 성부뿐인 마디에서, 머리 크기(폭 1.0~1.7칸·높이 0.8~1.4칸)이고 높이가 오선 칸에 맞고 기둥이 붙어 있으며
    (오선 밖이면 덧줄도 지나가는) '기타' 잉크 하나를 머리로 바꾼다. 빈 머리인지는 모자란 박으로 정한다(가사 획이 속을
    메워 잉크로는 가를 수 없다): 모자란 양이 2박 이상이면 빈 머리. 반환: 바꾼 개수."""
    from score import editing as ed
    H, W = gray.shape[:2]
    v = ed.validate(score)
    mby = {m.number: m for m in score.measures}
    n = 0
    # 덧줄이 머리를 가로지르면 덧줄을 지운 자리에서 머리가 위·아래 두 조각이 된다(보리밭 12마디) — 이웃한 '기타' 조각을
    # 하나로 합쳐 본다(합친 것을 머리로 바꾸면 조각들은 숨긴다)
    cand = [b for b in (blobs or []) if b.get("kind") in ("other", "text") and b.get("measure") in mby]
    merged = []
    used = set()
    for i, b in enumerate(cand):
        if i in used:
            continue
        grp_ = [b]
        bx0, by0, bx1, by1 = b["box"]
        il_ = b.get("il") or 20.0
        for j in range(i + 1, len(cand)):
            q = cand[j]
            if j in used or q.get("measure") != b.get("measure") or q.get("staff_no") != b.get("staff_no"):
                continue
            qx0, qy0, qx1, qy1 = q["box"]
            if qx0 <= bx1 + 0.3 * il_ and qx1 >= bx0 - 0.3 * il_ and qy0 <= by1 + 0.3 * il_ and qy1 >= by0 - 0.3 * il_:
                grp_.append(q)
                used.add(j)
                bx0, by0, bx1, by1 = min(bx0, qx0), min(by0, qy0), max(bx1, qx1), max(by1, qy1)
        if len(grp_) == 1:
            merged.append((b, [b]))
        else:
            nb = dict(b)
            nb["box"] = (bx0, by0, bx1, by1)
            merged.append((nb, grp_))
    for b, parts in merged:
        m = mby[b["measure"]]
        st = v.get(m.number)
        if not st or st[0] != "under":
            continue
        sn = b.get("staff_no", 1)
        mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
        if len({e.voice_no for e in mine}) > 1:
            continue
        grp = (staff_groups or {}).get(m.system)
        if not grp or sn - 1 >= len(grp):
            continue
        ys = grp[sn - 1]
        il = (ys[4] - ys[0]) / 4.0
        x0, y0, x1, y1 = b["box"]
        w, h = x1 - x0, y1 - y0
        if not (1.0 * il <= w <= 1.7 * il and 0.8 * il <= h <= 1.4 * il):
            continue
        cy = (y0 + y1) / 2.0
        k = (cy - ys[0]) / (il / 2.0)
        if abs(k - round(k)) > 0.3 or not (ys[0] - 3.5 * il <= cy <= ys[4] + 3.5 * il):
            continue
        if any(e.src_bbox and e.src_bbox[0] < x1 and e.src_bbox[0] + e.src_bbox[2] > x0 for e in mine):
            continue
        stem = _stem_dir(gray, b["box"], il)
        if stem is None:
            continue
        if cy > ys[4] + 0.6 * il or cy < ys[0] - 0.6 * il:
            # 덧줄: 머리 쪽 오선 밖 줄 자리마다 머리 양옆으로 삐져나온 가로선
            out_ = []
            ly = ys[4] + il if cy > ys[4] else ys[0] - il
            while (cy > ys[4] and ly <= cy + 0.3 * il) or (cy < ys[0] and ly >= cy - 0.3 * il):
                out_.append(ly)
                ly += il if cy > ys[4] else -il
            ok_l = True
            for ly in out_:
                r_ = int(round(ly))
                if not (0 <= r_ < H):
                    ok_l = False
                    break
                band = gray[max(0, r_ - 2):r_ + 3, int(max(0, x0 - 0.2 * il)):int(min(W, x1 + 0.2 * il))] < 140
                if band.size == 0 or band.any(axis=0).mean() < 0.8:
                    ok_l = False
                    break
            if not ok_l:
                continue
        miss = float(st[2]) - float(st[1])
        b["kind"] = "head"
        b["hollow"] = miss >= 2.0 - 1e-6
        b["small"] = False
        b["_under_lyric"] = True
        if len(parts) > 1:
            for q in parts:
                q["kind"] = "done"
            blobs.append(b)
        n += 1
    return n


def fill_triplet_gaps(score, blobs, staff_groups, gray=None):
    """[v7.32] 셋잇단 묶음에서 하나가 빠진 마디(하얀 겨울로 간다 8마디: 셋잇단 8분 셋 중 덧줄 위 가운데 B3을
    Audiveris가 놓쳐 2와 2/3박). 셋잇단 음이 3의 배수가 아니고, 모자란 양이 그 음 하나(또는 둘)와 같고, 묶음
    사이·바로 뒤에 읽지 못한 머리가 있으면 같은 길이의 셋잇단 음으로 넣는다. 반환: 알림 줄 목록."""
    from score import editing as ed
    from score.model import Element, _alter_map
    v = ed.validate(score)
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    score._gray_for_fix = gray
    out = []
    for m in score.measures:
        st = v.get(m.number)
        if not st or st[0] != "under":
            continue
        for sn in sorted({e.staff_no for e in m.elements}):
            tri = sorted([e for e in m.elements if e.staff_no == sn and e.in_triplet and e.kind == "note"
                          and e.src_bbox and e.chord_group == -1], key=lambda e: e.src_x)
            if not tri or len(tri) % 3 == 0:
                continue
            k = 3 - len(tri) % 3
            ql = tri[0].quarter_length()
            if any(abs(e.quarter_length() - ql) > 1e-6 for e in tri):
                continue
            miss = float(st[2]) - float(st[1])
            if abs(miss - k * ql) > 1e-3:
                continue
            grp = (staff_groups or {}).get(m.system)
            if not grp or sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            xa = tri[0].src_bbox[0] - 0.5 * il
            xb = tri[-1].src_bbox[0] + tri[-1].src_bbox[2] + 3.0 * il
            heads = sorted([b for b in blobs or [] if b.get("kind") == "head" and b.get("measure") == m.number
                            and b.get("staff_no", 1) == sn and xa <= b["box"][0] <= xb], key=lambda b: b["box"][0])
            if not heads and k == 1:
                # [v7.41] 셋잇단 첫 자리의 8분쉼표를 놓침(어머니 30마디 아래 성부: 쉼표 + A3 B3 셋잇단) — 빔 묶음별로
                # 둘뿐인 묶음 바로 앞에 쉼표 같은 잉크가 있으면 같은 길이의 셋잇단 쉼표를 넣는다
                bgs = {}
                for e in tri:
                    bgs.setdefault(e.beam_group, []).append(e)
                short = [g for bg_, g in bgs.items() if bg_ not in (-1, None) and len(g) == 2]
                if len(short) == 1:
                    g0 = sorted(short[0], key=lambda e: e.src_x)
                    xr = g0[0].src_bbox[0]
                    gray_ = getattr(score, "_gray_for_fix", None)
                    if gray_ is not None:
                        xa_, xb_ = int(xr - 1.6 * il), int(xr - 0.2 * il)
                        ya_, yb_ = int(ys[0] + 0.5 * il), int(ys[4] + 1.5 * il)
                        sub = gray_[max(0, ya_):yb_, max(0, xa_):max(0, xb_)] < 140
                        if sub.size:
                            rows = sub.mean(axis=1)
                            sub = sub[rows < 0.85]
                        if sub.size and sub.mean() > 0.03 and not any(
                                x.src_bbox and xa_ <= x.src_bbox[0] + x.src_bbox[2] / 2.0 <= xb_
                                for x in m.elements if x.staff_no == sn and x.voice_no == g0[0].voice_no):
                            r_ = Element(kind="rest", duration_base=g0[0].duration_base, dotted=False, staff_no=sn,
                                         voice_no=g0[0].voice_no, src_x=int(xr - 1.0 * il),
                                         src_bbox=(int(xr - 1.0 * il), int(ys[1]), int(0.8 * il), int(1.5 * il)),
                                         synthetic=True)
                            r_.in_triplet, r_.tup_actual, r_.tup_normal = True, g0[0].tup_actual, g0[0].tup_normal
                            r_.auto_added = True
                            # [v9.98] 원본에 찍힌 높이에(어머니 30마디: 아래 성부 쉼표가 보표 아래에 있다), 순서도 묶음 맨 앞에
                            from omr_bridge import source_extras as _sx
                            bx_ = _sx.locate_flag_rest(gray_, ys, il, xr - 2.4 * il, xr - 0.1 * il, g0[0].duration_base,
                                                       near=g0[0].src_bbox[1])
                            if bx_:
                                r_.src_bbox, r_.src_x, r_.synthetic = bx_, bx_[0], False
                            m.elements.insert(m.elements.index(g0[0]), r_)
                            if ed.validate(score).get(m.number, ("",))[0] in ("ok", "anacrusis", "time_change"):
                                out.append(m.number)
                                v = ed.validate(score)
                            else:
                                m.elements.remove(r_)
                continue
            if len(heads) != k:
                continue
            cl = staff_clefs.get(m.system) or []
            clef0 = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
            added = []
            for b in heads:
                x0, y0, x1, y1 = b["box"]
                cy = (y0 + y1) / 2.0
                clef = clef0
                for e in sorted(m.elements, key=lambda e: e.src_x):
                    if e.staff_no == sn and e.clef_change and e.src_x <= x0:
                        clef = e.clef_change
                dia = _DIA_TOP.get(clef, 38) - int(round((cy - ys[0]) / (il / 2.0)))
                step, octave = _STEP[dia % 7], dia // 7
                el = Element(kind="note", duration_base=tri[0].duration_base, dotted=tri[0].dotted, step=step,
                             octave=octave, alter=_alter_map(score.key_at(m.number)).get(step, 0),
                             src_bbox=(x0, y0, x1 - x0, y1 - y0), src_x=x0, staff_no=sn, voice_no=tri[0].voice_no,
                             synthetic=True)
                el.in_triplet, el.tup_actual, el.tup_normal = True, tri[0].tup_actual, tri[0].tup_normal
                el.beam_group = tri[0].beam_group if tri[0].beam_group == tri[-1].beam_group else -1
                el.auto_added = True
                m.elements.append(el)
                added.append((el, b))
            if ed.validate(score).get(m.number, ("",))[0] in ("ok", "anacrusis", "time_change"):
                for el, b in added:
                    b["kind"] = "done"
                out.append(m.number)
                v = ed.validate(score)
            else:
                for el, _b in added:
                    m.elements.remove(el)
    return [f"셋잇단에서 빠진 음표를 원본에서 채웠습니다: {', '.join(map(str, out))}마디"] if out else []


def recover_dropped_notes(score, blobs, gray, staff_groups, only=None):
    """[v3.90] Audiveris가 박자표를 잘못 읽고(9/8 → 6/8 등) 그 박자에 넘치는 음표를 내보내지 않은 마디를 되살린다.
    (성가 55번: 9/8을 6/8로 읽어 마디마다 뒤의 8분음표 셋이 통째로 빠짐 — 곡 전체 음표의 절반)
    마디가 '부족'이고 그 보표가 한 성부일 때, 기존 음표와 겹치지 않는 '빠진 머리' 잉크들을 음표로 넣는다.
      · 음높이: 오선 위 위치·음자리표·조표      · 길이: 빈 머리 = 2분(기둥 없으면 온), 검정 = 4분,
        기둥 끝 옆에 꼬리·빔 잉크가 있으면 8분, 머리 오른쪽에 점이 있으면 점음표
      · 그렇게 읽은 길이로 마디가 정확히 맞지 않으면 8분↔4분↔16분을 바꿔 가며 맞는 조합이 '하나뿐'일 때만
    넣은 뒤 마디가 정확히 맞을 때만 둔다. 반환: 알림 문구 목록."""
    from itertools import product
    from score import editing as ed
    from score.model import Element, _alter_map
    H, W = gray.shape[:2]
    good = ("ok", "anacrusis", "time_change")
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    done = []

    def dots_right(box, il):
        x0, y0, x1, y1 = box
        cy = (y0 + y1) / 2.0
        xa, xb = int(x1 + 0.1 * il), int(min(W, x1 + 1.3 * il))
        # [v7.22] 줄(덧줄) 위 머리의 점은 위 칸 가운데(머리보다 반 칸 위)에 찍힌다 — 창 위쪽을 0.75칸에서 0.95칸으로
        # (보리밭 5마디: 덧줄 위 C4 점2분음표의 점 윗변이 0.75칸 창 가장자리에 닿아 '잘린 조각'으로 버려졌다)
        ya, yb = int(max(0, cy - 0.95 * il)), int(min(H, cy + 0.45 * il))
        if xb - xa < 3 or yb - ya < 3:
            return 0
        reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
        n, _l, st, _c = _ccs(reg, 8)
        return sum(1 for j in range(1, n)
                   if 0.15 * il <= st[j][2] <= 0.6 * il and 0.15 * il <= st[j][3] <= 0.6 * il
                   and abs(st[j][2] - st[j][3]) <= 0.3 * il
                   # 창 가장자리에 걸린 조각은 점이 아니다(16분음표 꼬리 끝이 잘려 점처럼 보임 — 성가 55번 16마디)
                   and st[j][0] > 0 and st[j][1] > 0
                   and st[j][0] + st[j][2] < reg.shape[1] and st[j][1] + st[j][3] < reg.shape[0])

    def flag_ink(box, stem, il, left=False, beams=False):
        x0, y0, x1, y1 = box
        if stem == "up":
            xa, xb, ya, yb = x1 + 0.15 * il, x1 + 1.0 * il, y0 - 3.4 * il, y0 - 1.5 * il
            if left:                                   # 빔의 마지막 음표: 빔이 기둥 왼쪽에 있다
                xa, xb = x1 - 1.1 * il, x1 - 0.25 * il
        else:
            xa, xb, ya, yb = x0 + 0.25 * il, x0 + 1.1 * il, y1 + 1.5 * il, y1 + 3.4 * il
            if left:
                xa, xb = x0 - 1.0 * il, x0 - 0.15 * il
        xa, xb, ya, yb = int(max(0, xa)), int(min(W, xb)), int(max(0, ya)), int(min(H, yb))
        if xb - xa < 3 or yb - ya < 3:
            return 0.0
        reg = gray[ya:yb, xa:xb] < 140
        if beams:
            # 빔은 창 바깥쪽 끝까지 이어진다(꼬리는 닿지 않음). 그 끝 세로줄의 잉크 토막 수 = 빔 줄 수.
            # 오선(얇음)은 빼고 0.25칸 이상 두꺼운 토막만 센다.
            col = reg[:, :3].any(axis=1) if left else reg[:, -3:].any(axis=1)
            # [v4.00] 빔은 기둥까지 이어진다 — 기둥 쪽 가장자리에도 (기울기만큼 위아래 여유를 두고) 잉크가 있어야
            # 한다. 기둥 옆에 떨어져 있는 글자(코드 이름 'F')를 빔으로 세지 않게(성가 71번).
            near = reg[:, -3:].any(axis=1) if left else reg[:, :3].any(axis=1)
            pad = max(1, int(0.35 * il))
            near_d = np.convolve(near.astype(np.uint8), np.ones(2 * pad + 1, np.uint8), mode="same") > 0
            col = col & near_d
            runs, n = 0, 0
            for v in list(col) + [False]:
                if v:
                    n += 1
                else:
                    if n >= 0.25 * il:
                        runs += 1
                    n = 0
            return runs
        if not left:
            # [v4.00] 기둥에 이어진 잉크만 꼬리로 센다 — 기둥 위의 코드 글자("Fm")를 꼬리로 보아 4분을 8분으로
            # 넣었다(성가 71번 8·10마디). 기둥 쪽 가장자리에서 시작해 이어진 덩어리만 남긴다.
            sx_ = x1 if stem == "up" else x0
            ea = int(max(0, sx_ - 0.2 * il))
            if ea < xa:
                ext = (gray[ya:yb, ea:xb] < 140).astype(np.uint8)
                n_, lab_, _s, _c = _ccs(ext, 8)
                edge = int(min(ext.shape[1], max(2, round(0.45 * il))))
                keep_ids = set(np.unique(lab_[:, :edge])) - {0}
                if keep_ids:
                    reg = np.isin(lab_, list(keep_ids))[:, xa - ea:]
                else:
                    return 0.0
        return float(reg.mean())

    v_all = ed.validate(score)
    for m in sorted(score.measures, key=lambda q: q.number):
        if only is not None and m.number != only:
            continue
        st = v_all.get(m.number)
        free = bool(getattr(m, "free_meter", False))
        # [v4.00] 마디 길이는 맞는데 읽히지 않은 머리가 남아 있다: 16분음표 둘을 8분 하나씩으로 읽고 나머지를 버린 것
        # (성가 70번 14마디: 8·16·16·8·16·16 → 8·8·8·8 + 머리 둘). 꼬리가 두 줄인 8분을 16분으로 바꾸면
        # 그만큼 모자라고, 남은 머리가 그 자리를 정확히 채우면 받아들인다.
        demoted = []
        if st and st[0] in good and not free:
            for e in m.elements:
                if e.kind != "note" or e.is_grace or e.duration_base not in (4, 8) or e.dotted \
                        or getattr(e, "beam_group", -1) != -1 or not e.src_bbox:
                    continue
                if e.duration_base == 4 and getattr(e, "chord_group", -1) not in (-1, None):
                    continue
                grp_ = (staff_groups or {}).get(m.system)
                if not grp_ or e.staff_no - 1 >= len(grp_):
                    continue
                il_ = (grp_[e.staff_no - 1][4] - grp_[e.staff_no - 1][0]) / 4.0
                hb_ = [b for b in blobs if b.get("kind") == "head" and b.get("measure") == m.number
                       and b.get("staff_no") == e.staff_no and (b["box"][3] - b["box"][1]) >= 0.72 * il_]
                if not hb_:
                    continue
                if e.duration_base == 8:
                    if _flag_strokes(gray, e, il_) >= 2:
                        demoted.append((e, 8))
                        e.duration_base = 16
                else:
                    # [v4.53] 꼬리 있는 8분음표를 4분으로 읽고 바로 뒤 8분 하나를 빼먹어 마디가 맞아 보이는 경우
                    # (그대를 사랑해 2마디 A8. G16 F8 F8 → A8. G16 F4): Audiveris가 찾은 '빠진 머리'가 그 음 뒤
                    # 6칸 안에 있고, 이 음의 기둥 끝에 꼬리 잉크가 한두 줄 있을 때만
                    if not any(b.get("from_omr") and 0 < (b["box"][0] - e.src_bbox[0]) < 6 * il_ for b in hb_):
                        continue
                    k_ = _flag_strokes(gray, e, il_)
                    if 1 <= k_ <= 2:
                        demoted.append((e, 4))
                        e.duration_base = 8 if k_ == 1 else 16
            if demoted:
                st = ed.validate(score).get(m.number)
        if not st or not (st[0] == "under" or (free and st[0] in good)):
            for e, b0 in demoted:
                e.duration_base = b0
            continue
        cap = st[2]
        for sn in sorted({e.staff_no for e in m.elements}):
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if len({e.voice_no for e in mine}) != 1:
                continue
            grp = (staff_groups or {}).get(m.system)
            if not grp or sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            xs_have = [(e.src_bbox[0] + e.src_bbox[2] / 2.0) for e in mine if e.src_bbox]
            cand = [b for b in blobs if b.get("kind") == "head" and b.get("measure") == m.number
                    and b.get("staff_no") == sn
                    and (b["box"][3] - b["box"][1]) >= 0.72 * il      # [v4.00] 납작한 조각(빔·글자 토막)은 머리가 아니다
                    and all(abs((b["box"][0] + b["box"][2]) / 2.0 - x) > 0.9 * il for x in xs_have)]
            # [v7.22] 같은 머리를 두 길로 찾은 것(Audiveris 머리 + 빈 머리 훑기)은 하나만 — 마디선으로 마디를 정하면서
            # 둘이 함께 들어와 성가 400번 13마디(끝 마디 2분음표)를 두 개로 넣으려다 실패했다
            _uniq = []
            for b in sorted(cand, key=lambda b: (not b.get("from_omr"), b["box"][0])):
                bcx, bcy = (b["box"][0] + b["box"][2]) / 2.0, (b["box"][1] + b["box"][3]) / 2.0
                if any(abs(bcx - (q["box"][0] + q["box"][2]) / 2.0) < 0.5 * il
                       and abs(bcy - (q["box"][1] + q["box"][3]) / 2.0) < 0.4 * il for q in _uniq):
                    continue
                _uniq.append(b)
            cand = _uniq
            # [v7.32] 같은 x의 머리들은 화음 하나(아빠 사랑해요 15마디: 끝 8분 화음 B4·F4를 Audiveris가 통째로 놓침 —
            # 둘을 따로 세면 8분 둘(1박)이 되어 길이가 안 맞았다). 대표 하나로 길이를 맞추고 나머지는 같은 길이로 붙인다.
            _mates = {}
            _reps = []
            for b in sorted(cand, key=lambda b: b["box"][0]):
                bcx = (b["box"][0] + b["box"][2]) / 2.0
                r = next((q for q in _reps if abs((q["box"][0] + q["box"][2]) / 2.0 - bcx) < 0.5 * il), None)
                if r is None:
                    _reps.append(b)
                    _mates[id(b)] = []
                else:
                    _mates[id(r)].append(b)
            cand = _reps
            if not cand or len(cand) > 7:
                continue
            cand.sort(key=lambda b: b["box"][0])
            # [v7.32] 화음은 한 번만 센다(전에는 화음 구성음마다 더해 화음 마디에서는 늘 '넘침'으로 보고 건너뜀)
            _seen_cg = set()
            _have = 0.0
            for e in mine:
                cg = getattr(e, "chord_group", -1)
                if cg not in (-1, None):
                    if cg in _seen_cg:
                        continue
                    _seen_cg.add(cg)
                _have += e.quarter_length()
            missing = cap - _have
            cl = staff_clefs.get(m.system) or []
            clef0 = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
            guess = []
            for b in cand:
                stem = _stem_dir(gray, b["box"], il)
                dot = dots_right(b["box"], il) >= 1
                if b.get("hollow"):
                    base = 2 if stem else 1
                    opts = [base]
                else:
                    # 꼬리 자리 잉크 비율(성가 8곡 실측): 4분 0.00~0.14, 8분 0.16~0.29, 16분 0.38
                    fi = flag_ink(b["box"], stem, il) if stem else 0.0
                    if stem:
                        ns = _blob_flag_strokes(gray, b["box"], stem, il)
                        if ns is not None:                 # 꼬리 줄 수를 셀 수 있으면 그것이 우선
                            fi = (0.0, 0.2, 0.4)[min(ns, 2)]
                    if stem:
                        br = flag_ink(b["box"], stem, il, beams=True)
                        bl_ = flag_ink(b["box"], stem, il, left=True, beams=True)
                        b["_beam"] = (bool(bl_), bool(br))
                        if free and max(br, bl_):      # 빔으로 묶인 음표: 빔 줄 수로 길이를 정한다
                            fi = 0.4 if max(br, bl_) >= 2 else 0.2
                    base = 16 if fi >= 0.32 else (8 if fi >= 0.15 else 4)
                    opts = [base] + [x for x in (8, 4, 16) if x != base]
                guess.append((b, stem, dot, opts))

            def ql(base, dot):
                return 4.0 / base * (1.5 if dot else 1.0)
            pick = None
            targets = [missing]
            # [v4.70] 끝 마디는 못갖춘 첫 마디를 채우는 길이도 맞는 답이다(성가 400번: 첫 마디 1.5박 + 끝 마디 2.5박)
            ms_ = sorted(score.measures, key=lambda q: q.number)
            if m is ms_[-1] and len(ms_) >= 2 and m is not ms_[0]:
                f0 = ms_[0]
                fl = f0.quarter_sum(ed._capacity_of(score, f0))
                if 0 < fl < cap - 0.01:
                    targets.append(missing - fl)
            for missing in targets:
                if free:             # 낭송 마디(박자 없음): 길이 합을 맞춰 볼 수 없으니 읽은 그대로 넣는다
                    pick = [g[3][0] for g in guess]
                elif abs(sum(ql(g[3][0], g[2]) for g in guess) - missing) < 1e-6:
                    pick = [g[3][0] for g in guess]
                else:
                    sols = [c for c in product(*[g[3] for g in guess])
                            if abs(sum(ql(bv, g[2]) for bv, g in zip(c, guess)) - missing) < 1e-6]
                    if sols:
                        # 읽은 값에서 가장 적게 바꾼 조합이 하나뿐일 때만
                        cost = lambda c: sum(1 for bv, g in zip(c, guess) if bv != g[3][0])
                        sols.sort(key=cost)
                        if len(sols) == 1 or cost(sols[0]) < cost(sols[1]):
                            pick = list(sols[0])
                if pick is not None:
                    break
            if pick is None:
                continue
            voice = mine[0].voice_no if mine else (1 if sn == 1 else 5)
            added = []
            for (b, stem, dot, _o), base in zip(guess, pick):
                x0, y0, x1, y1 = b["box"]
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                clef = clef0
                for mm in sorted(score.measures, key=lambda q: q.number):
                    if mm.system != m.system or mm.number > m.number:
                        continue
                    for e in sorted(mm.elements, key=lambda e: e.src_x):
                        if e.staff_no == sn and e.clef_change and (mm.number < m.number or e.src_x <= cx):
                            clef = e.clef_change
                steps = int(round((cy - ys[0]) / (il / 2.0)))
                dia = _DIA_TOP.get(clef, 38) - steps
                step, octave = _STEP[dia % 7], dia // 7
                el = Element(kind="note", duration_base=base, dotted=bool(dot), step=step, octave=octave,
                             alter=_alter_map(score.key_at(m.number)).get(step, 0),
                             src_bbox=(x0, y0, x1 - x0, y1 - y0), src_x=x0, staff_no=sn, voice_no=voice,
                             synthetic=True)
                if stem in ("up", "down"):
                    el.stem_dir_img = stem
                el.auto_added = True
                m.elements.append(el)
                added.append((el, b))
                if _mates.get(id(b)):
                    cg_ = max([q.chord_group for mm in score.measures for q in mm.elements] + [0]) + 1
                    el.chord_group = cg_
                    for b2 in _mates[id(b)]:
                        u0, v0, u1, v1 = b2["box"]
                        dia2 = _DIA_TOP.get(clef, 38) - int(round(((v0 + v1) / 2.0 - ys[0]) / (il / 2.0)))
                        st2_, oc2_ = _STEP[dia2 % 7], dia2 // 7
                        el2 = Element(kind="note", duration_base=base, dotted=bool(dot), step=st2_, octave=oc2_,
                                      alter=_alter_map(score.key_at(m.number)).get(st2_, 0),
                                      src_bbox=(u0, v0, u1 - u0, v1 - v0), src_x=x0, staff_no=sn, voice_no=voice,
                                      synthetic=True)
                        el2.chord_group = cg_
                        el2.auto_added = True
                        if stem in ("up", "down"):
                            el2.stem_dir_img = stem
                        m.elements.append(el2)
                        b2["kind"] = "done"
            # 빔: 오른쪽으로 빔이 나간 음표부터 왼쪽에서 빔이 들어온 음표까지 한 묶음
            bg = max([e.beam_group for e in m.elements if e.beam_group is not None] + [0])
            prev = None
            for el, b in added:
                bl_, br = b.pop("_beam", (False, False))
                if el.duration_base < 8:
                    prev = None
                    continue
                if bl_ and prev is not None:
                    el.beam_group = prev.beam_group
                elif br:
                    bg += 1
                    el.beam_group = bg
                prev = el if (br and el.beam_group != -1) else None
            for el, _b in added:                       # 혼자 남은 묶음은 꼬리로
                if el.beam_group != -1 and sum(1 for q, _ in added if q.beam_group == el.beam_group) < 2:
                    el.beam_group = -1
            if ed.validate(score).get(m.number, ("",))[0] in good:
                for _el, b in added:
                    if b in blobs:
                        blobs.remove(b)
                uh = getattr(m, "unexplained_heads", None) or {}
                if uh.get(sn):
                    uh[sn] = max(0, uh[sn] - len(added))
                    if not uh[sn]:
                        uh.pop(sn)
                done.append(f"{m.number}마디 {len(added)}개")
            else:
                for el, _b in added:
                    m.elements.remove(el)
        if demoted and ed.validate(score).get(m.number, ("",))[0] not in good:
            for e, b0 in demoted:
                e.duration_base = b0
    return ([f"Audiveris가 내보내지 않은 음표를 원본에서 읽어 넣었습니다(넣으면 마디가 정확히 맞는 경우만): "
             + ", ".join(done[:12]) + (" …" if len(done) > 12 else "")] if done else [])


# ---------------------------------------------------------------------------
# [v4.50] 국악식 박자표 — 숫자 위, 음표 아래(4 위·점4분음표 아래 = 점4분음표 4개 = 12/8)
# 교과서 민요(이어도 사나·밀양아리랑·강원도아리랑·아리랑…)는 박자표를 이렇게 적는다. Audiveris는 숫자는 버리고
# 아래 음표를 1마디 첫 음으로 읽는다 → 1마디가 넘치고, 박자를 몰라 다른 마디 검사도 틀린다.
# ---------------------------------------------------------------------------
def _read_gugak_digit(ink, il, near=None):
    """국악식 박자표 위 숫자(2~16) 읽기 — 맞는 숫자, 또는 확실하지 않으면 None."""
    from . import brush
    t = brush._trim(ink) if ink is not None else None
    if t is None:
        return None
    sc = []
    for n in range(2, 17):
        best = 0.0
        for f in (0.85, 0.95, 1.05, 1.15):
            tt = brush._digits_template(str(n), il * f)
            if tt is None or not (0.7 <= tt.shape[0] / max(1, t.shape[0]) <= 1.45):
                continue
            best = max(best, brush._iou_centered(t, tt))
        sc.append((best, n))
    sc.sort(reverse=True)
    if near is not None:                                 # [v10.0] 비슷하게 맞는 수를 모두(마디 길이로 고르게)
        near += [n for v, n in sc if v >= 0.85 and v >= sc[0][0] - 0.08]
    if sc[0][0] >= 0.6 and sc[0][0] - sc[1][0] >= 0.08:
        return sc[0][1]
    # [v6.60] 두 자리 수(10·12·16)는 앞자리 '1'이 같아 차이가 작다 — 아주 잘 맞고(0.85 이상) 같은 앞자리끼리면
    # 0.025 차이로도 받는다(편수대엽의 '10')
    if sc[0][0] >= 0.85 and sc[0][1] >= 10 and sc[1][1] >= 10 and sc[0][0] - sc[1][0] >= 0.025:
        return sc[0][1]
    return None


def detect_gugak_time(score, gray, staff_groups, force=False):
    """국악식 박자표면 (N, 음표 기본 길이, 점, [박자표로 읽힌 음표들])을, 아니면 None.
    조건: 첫 줄 1마디, 보표마다 맨 앞 요소가 음표이고 그 위(오선 위쪽 절반)에 굵은 숫자 잉크가 있다.
    보표가 둘 이상이면 모두 같은 x·같은 길이여야 한다. 숫자 N은 다른 마디들의 길이로 정한다(길이 ÷ 음표 길이가
    정수일 때만) — 숫자 글자를 읽지 않아도 되고, 엉뚱한 곡에 붙을 위험도 줄인다."""
    if (getattr(score, "time_sig_known", True) and not force) or not score.measures:
        return None
    ms = sorted(score.measures, key=lambda m: m.number)
    m1 = ms[0]
    grp = (staff_groups or {}).get(m1.system) or []
    if not grp:
        return None
    H, W = gray.shape[:2]
    picks = []
    for sn, ys in enumerate(grp, start=1):
        els = [e for e in m1.elements if e.staff_no == sn and not e.is_grace and e.src_bbox]
        if not els:
            continue
        first = min(els, key=lambda e: e.src_bbox[0])
        if first.kind != "note" or first.duration_base not in (2, 4, 8, 16):
            return None
        if any(o is not first and o.kind == "note" and abs(o.src_x - first.src_x) < 3 and o.staff_no == sn
               for o in m1.elements):
            return None                                   # 화음
        il = (ys[4] - ys[0]) / 4.0
        x, y, w, h = first.src_bbox
        cx, cy = x + w / 2.0, y + h / 2.0
        if not (ys[2] - 0.2 * il <= cy <= ys[4] + 0.6 * il):
            return None                                   # 머리가 오선 아래쪽 절반에
        x0, x1 = int(cx - 0.95 * il), int(cx + 0.95 * il)
        y0, y1 = int(ys[0] - 0.4 * il), int(cy - 0.6 * il)
        if x0 < 0 or y1 - y0 < 1.0 * il or x1 > W:
            return None
        # [v6.60] 두 자리 수('10')는 폭이 넓다 — 양옆 0.55칸이 숫자 잉크로 이어져 있으면 그만큼 넓힌다
        for _k in range(2):
            ext_ = int(0.55 * il)
            lft = (gray[y0:y1, max(0, x0 - 2):x0 + 2] < 140).any()
            rgt = (gray[y0:y1, x1 - 2:min(W, x1 + 2)] < 140).any()
            # (오선은 어디에나 있으니 오선 줄을 뺀 잉크로 본다)
            rows_ = np.ones(y1 - y0, bool)
            for ly in ys:
                a_, b_ = int(round(ly - 0.15 * il)) - y0, int(round(ly + 0.15 * il)) + 1 - y0
                rows_[max(0, a_):max(0, b_)] = False
            lft = (gray[y0:y1, max(0, x0 - 2):x0 + 2][rows_] < 140).any()
            rgt = (gray[y0:y1, x1 - 2:min(W, x1 + 2)][rows_] < 140).any()
            if lft and x0 - ext_ >= 0:
                x0 -= ext_
            if rgt and x1 + ext_ <= W:
                x1 += ext_
            if not (lft or rgt):
                break
        sub = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
        for ly in ys:                                     # 오선 지우기
            a_, b_ = int(round(ly - 0.12 * il)) - y0, int(round(ly + 0.12 * il)) + 1 - y0
            if b_ > 0 and a_ < sub.shape[0]:
                sub[max(0, a_):b_, :] = 0
        stem = getattr(first, "src_stem", None)
        if stem:                                          # 음표 자기 기둥(위로 뻗은 경우)은 숫자가 아니다
            sx_ = int(round(stem[0])) - x0
            sub[:, max(0, sx_ - 2):sx_ + 3] = 0
        if sub.mean() < 0.12:
            return None
        cols = np.nonzero(sub.sum(axis=0) > 0)[0]
        rows = np.nonzero(sub.sum(axis=1) > 0)[0]
        if len(cols) < 0.6 * il or len(rows) == 0 or rows[-1] - rows[0] < 1.1 * il:
            return None                                   # 숫자 크기(폭 0.6칸·높이 1.1칸 이상)
        picks.append(first)
        if len(picks) == 1:
            digit_ink, digit_il = sub > 0, il
    if not picks:
        return None
    if len({(p.duration_base, bool(p.dotted), bool(getattr(p, "double_dot", False))) for p in picks}) != 1:
        return None
    if max(p.src_x for p in picks) - min(p.src_x for p in picks) > 1.0 * ((grp[0][4] - grp[0][0]) / 4.0):
        return None
    unit = picks[0].quarter_length()
    if unit <= 0:
        return None
    # 다른 마디들의 길이(보표·성부별 합의 최댓값)의 최빈값
    from collections import Counter
    lens = Counter()
    for m in ms[1:]:
        per = {}
        for e in m.elements:
            if e.is_grace:
                continue
            k = (e.staff_no, e.voice_no)
            if e.chord_group != -1 and any(o is not e and o.chord_group == e.chord_group and
                                           (o.staff_no, o.voice_no) == k and id(o) < id(e) for o in m.elements):
                continue
            per[k] = per.get(k, 0.0) + e.quarter_length()
        if per:
            lens[round(max(per.values()) * 8) / 8.0] += 1
    # [v4.61] 숫자 글자를 먼저 읽는다(옹헤야: 숫자 4인데, 이 단계의 성부가 어지러워 마디 길이 최빈값이 5박으로 나와
    # 5/4로 정해지고 마디 10개가 '부족'). 글꼴 숫자와 뚜렷하게 맞으면(0.6 이상, 다음 후보보다 0.08 이상) 그 숫자를 쓴다.
    N_read = _read_gugak_digit(digit_ink, digit_il)
    if N_read:
        return N_read, picks[0].duration_base, bool(picks[0].dotted), picks
    if not lens:
        return None
    # 가장 흔한 길이부터, 한 박 음표의 정수 배인 첫 길이(사랑가: 6.5박·6박이 셋씩 — 6박이 4 × 점4분)
    for L, n in lens.most_common():
        if n < max(2, 0.3 * (len(ms) - 1)):
            break
        N = L / unit
        if abs(N - round(N)) <= 0.02 and 2 <= round(N) <= 16:
            return int(round(N)), picks[0].duration_base, bool(picks[0].dotted), picks
    return None


def detect_gugak_time_in_symbol(score, gray, staff_groups, keep=False):
    """[v7.14] Audiveris가 국악식 박자표(숫자 + 그 아래 음표) 전체를 ₵·C 기호로 읽어 버린 경우(천재교육 강원도 아리랑:
    '10' 위·8분음표 아래를 2/2로 읽고 그 음표도 지움): 1마디 첫 음 앞, 오선 위쪽 절반에서 숫자를 읽고, 숫자 바로 아래
    작은 머리의 꼬리 수·점으로 단위 음표를 정한다. (N, 단위 음표 길이, 점, []) 또는 None."""
    ms = sorted(score.measures, key=lambda m: m.number)
    if not ms:
        return None
    m1 = ms[0]
    grp = (staff_groups or {}).get(m1.system) or []
    if not grp:
        return None
    ys = grp[0]
    il = (ys[4] - ys[0]) / 4.0
    els = [e for e in m1.elements if e.staff_no == 1 and not e.is_grace and e.src_bbox]
    if not els:
        return None
    fx = min(e.src_bbox[0] for e in els)
    H, W = gray.shape[:2]
    xa, xb = int(max(0, fx - 6 * il)), int(fx - 0.2 * il)
    ya, yb = int(ys[0] - 0.25 * il), int(ys[2] + 0.15 * il)
    if xb - xa < il:
        return None
    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    if keep:                                             # [v10.0] 오선이 숫자를 지나는 곳의 잉크를 남긴다(초수대엽 '16'의 6이 조각남)
        from .source_extras import _no_staff
        reg = _no_staff(reg, ys, ya, il).astype(np.uint8)
    else:
        for ly in ys:
            a_, b_ = int(round(ly - 0.12 * il)) - ya, int(round(ly + 0.12 * il)) + 1 - ya
            if b_ > 0 and a_ < reg.shape[0]:
                reg[max(0, a_):b_, :] = 0
        reg = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(0.3 * il)))))
    if keep:                                             # 바로 아래 음표 머리에 닿은 숫자를 떼고, 위아래로 갈라진 조각은 한 숫자로
        reg[int(ys[2] - 0.02 * il) - ya:] = 0
    n, lab, stt, _c = _ccs(reg, 8)                     # (오선을 지우며 끊긴 숫자 획을 세로로 다시 이음)
    if keep:
        for j in sorted(range(1, n), key=lambda q: -stt[q][3]):
            for q in range(1, n):
                ov = min(stt[j][0] + stt[j][2], stt[q][0] + stt[q][2]) - max(stt[j][0], stt[q][0])
                if q != j and stt[q][4] > 0 and stt[j][4] > 0 and stt[j][1] > 0 and stt[q][1] > 0 and ov >= 0.6 * min(stt[j][2], stt[q][2]):
                    lab[lab == q] = j
                    x0_, y0_ = min(stt[j][0], stt[q][0]), min(stt[j][1], stt[q][1])
                    x1_, y1_ = max(stt[j][0] + stt[j][2], stt[q][0] + stt[q][2]), max(stt[j][1] + stt[j][3], stt[q][1] + stt[q][3])
                    stt[j] = (x0_, y0_, x1_ - x0_, y1_ - y0_, stt[j][4] + stt[q][4])
                    stt[q][4] = stt[q][3] = 0
    digs = []
    for j in range(1, n):
        bx, by, bw, bh, ar = (int(v) for v in stt[j])
        if by <= 0 or (by + bh >= reg.shape[0] - 1 and not keep):
            continue                                     # 위·아래로 이어지는 것(올림표·음자리표)
        if not (1.0 * il <= bh <= 2.1 * il and 0.25 * il <= bw <= 1.6 * il):
            continue
        digs.append((bx, by, bw, bh, j))
    if not digs:
        return None if keep else detect_gugak_time_in_symbol(score, gray, staff_groups, keep=True)
    digs.sort()
    grp_d = [digs[-1]]                                   # 첫 음에 가장 가까운 숫자 묶음(두 자리 수는 0.6칸 안에 붙음)
    for d in reversed(digs[:-1]):
        if grp_d[0][0] - (d[0] + d[2]) <= 0.6 * il:
            grp_d.insert(0, d)
        else:
            break
    dx0 = min(d[0] for d in grp_d)
    dx1 = max(d[0] + d[2] for d in grp_d)
    dy1 = max(d[1] + d[3] for d in grp_d)
    ink = np.zeros_like(reg, dtype=bool)
    for d in grp_d:
        ink |= lab == d[4]
    near = []
    N = _read_gugak_digit(ink[:, dx0:dx1], il, near)
    if not N and not (keep and near):
        return None if keep else detect_gugak_time_in_symbol(score, gray, staff_groups, keep=True)
    # 숫자 바로 아래의 머리(채워진 타원)
    hx0, hx1 = int(xa + dx0 - 0.5 * il), int(xa + dx1 + 0.5 * il)
    hy0, hy1 = int(ya + dy1 + 0.1 * il), int(min(H, ys[4] + 2.5 * il))
    sub = (gray[hy0:hy1, hx0:hx1] < 140).astype(np.uint8)
    for ly in ys:
        a_, b_ = int(round(ly - 0.12 * il)) - hy0, int(round(ly + 0.12 * il)) + 1 - hy0
        if b_ > 0 and a_ < sub.shape[0]:
            sub[max(0, a_):b_, :] = 0
    sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                            (max(3, int(0.5 * il)),) * 2))
    n2, _l2, st2, _c2 = _ccs(sub, 8)
    heads = [tuple(int(v) for v in st2[j]) for j in range(1, n2)
             if 0.8 * il <= st2[j][2] <= 1.7 * il and 0.6 * il <= st2[j][3] <= 1.3 * il]
    if len(heads) != 1:
        return None
    bx, by, bw, bh, _ar = heads[0]
    box = (hx0 + bx, hy0 + by, hx0 + bx + bw, hy0 + by + bh)
    sd = _stem_dir(gray, box, il)
    if sd is None:
        base = 2
    else:
        k = _blob_flag_strokes(gray, box, sd, il)
        base = {0: 4, 1: 8, 2: 16}.get(k if k is not None else -1)
        if base is None:
            return None
    # 점: 머리 오른쪽 0.2~1.0칸의 작은 동그라미
    dz = (gray[int(box[1] - 0.4 * il):int(box[3] + 0.2 * il), int(box[2] + 0.15 * il):int(box[2] + 1.0 * il)] < 140)
    dotted = False
    if dz.size:
        n3, _l3, st3, _c3 = _ccs(dz.astype(np.uint8), 8)
        dotted = any(0.2 * il <= st3[j][2] <= 0.6 * il and 0.2 * il <= st3[j][3] <= 0.6 * il for j in range(1, n3))
    if not N:                                            # 10과 16처럼 모양이 비슷하면 마디 길이와 맞는 하나만
        lens = {round(sum(e.quarter_length() for e in m.elements if not e.is_grace and e.staff_no == 1), 4) for m in ms}
        fit = [q for q in near if any(abs(q * 4.0 / base * (1.5 if dotted else 1.0) - v) < 1e-3 for v in lens)]
        if len(fit) != 1:
            return None
        N = fit[0]
    return N, base, dotted, []


def apply_gugak_time(score, det):
    """detect_gugak_time 결과를 악보에 적용: 박자표로 읽힌 음표를 지우고 박자를 정한다. 박자 (분자, 분모)를 돌려준다."""
    N, base, dotted, picks = det
    if dotted:
        beats, beat_type = N * 3, base * 2               # 점4분 × 4 = 12/8, 점2분 × 2 = 6/4
    else:
        beats, beat_type = N, base
    for m in score.measures:
        for p in picks:
            if p in m.elements:
                m.elements.remove(p)
                # [v4.61] 박자표 숫자를 Audiveris가 쉼표로 읽은 것도 지운다(한오백년 중1: 숫자 12가 8분쉼표로 읽혀 1마디가 넘침)
                if p.src_bbox:
                    px, py, pw, ph = p.src_bbox
                    for r in [e for e in m.elements if e.kind == "rest" and e.src_bbox and e.staff_no == p.staff_no]:
                        rx, ry, rw, rh = r.src_bbox
                        if px - 1.2 * pw <= rx + rw / 2.0 <= px + 2.2 * pw and ry + rh / 2.0 < py:
                            m.elements.remove(r)
    pid = {id(p) for p in picks}
    # [v4.52] 박자표 음표 자리(머리·기둥·점) — 미인식 잉크 찾기(붓 후보)에서 뺀다. 이 음표는 악보에서 지웠으므로
    # 그 잉크(특히 Audiveris가 기둥으로 안 읽은 아래 기둥)가 '원본에만 남은 잉크'로 주황 상자가 되었다.
    first_sys = min(score.measures, key=lambda m: m.number).system
    score._gugak_boxes = [(first_sys, p.staff_no, p.src_bbox) for p in picks if p.src_bbox]
    for a in list(score.arcs):
        if id(a.start) in pid or id(a.stop) in pid:
            score.arcs.remove(a)
            other = a.stop if id(a.start) in pid else a.start
            other.tie_stop = other.tie_start = False if a.kind == "tie" else other.tie_start
    score.beats, score.beat_type = beats, beat_type
    score.time_sig_known = True
    score.ts_symbol = f"gugak:{N}:{base}:{1 if dotted else 0}"
    # [v4.61] 박자표를 몰라 줄마다 짐작해 둔 용량(target_capacity)은 이제 필요 없다(옹헤야 3째 줄: 5박으로 짐작돼
    # 4박 마디가 '부족'). 국악식 박자표는 곡 전체에 하나뿐이다.
    cap_ = beats * 4.0 / beat_type
    for m in score.measures:
        if m.target_capacity is not None and abs(m.target_capacity - cap_) > 1e-6 and \
                not getattr(m, "time_sig_change", None):
            m.target_capacity = None
    first = min(score.measures, key=lambda m: m.number)
    first.ts_printed = (beats, beat_type, score.ts_symbol)
    return beats, beat_type


def flatten_sequential_voices(score, gray, staff_groups, blobs=None):
    """[v4.50] 한 보표의 두 성부가 가로로 겹치지 않고 '앞 성부 다음 뒷 성부'로 이어지면 실은 한 성부다
    (이어도 사나 11마디: Audiveris가 X 머리 일곱을 셋·넷으로 나눠 두 성부로 적고, 둘째 성부의 8분 하나를 4분으로).
    한 줄로 모아 마디가 맞으면 받아들이고, 넘치면 꼬리·빔이 보이는 4분음표 하나를 8분으로 줄여 맞으면 받아들인다.
    아니면 되돌린다. 반환: 알림 문구 목록."""
    from score import editing as ed
    out = []
    for m in score.measures:
        for sn in sorted({e.staff_no for e in m.elements}):
            es = sorted((e for e in m.elements if e.staff_no == sn and not e.is_grace and e.src_bbox),
                        key=lambda e: e.src_bbox[0])
            voices = {e.voice_no for e in es}
            if len(voices) < 2:
                continue
            grp = (staff_groups or {}).get(m.system) or []
            if sn - 1 >= len(grp):
                continue
            il = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
            # 성부가 바뀌는 횟수가 1번(앞 덩어리·뒤 덩어리)이고, 이웃한 두 요소가 같은 x에 있지 않다
            # 어느 두 요소도 같은 때(같은 x)에 있지 않으면 — 성부가 번갈아 나와도(이어도 사나 2마디 받는소리:
            # 쉼표는 1성부, 다음 8분 셋은 2성부, 끝 둘은 다시 1성부) — 실은 한 줄이다
            if any(b.src_bbox[0] - a.src_bbox[0] < 0.6 * il for a, b in zip(es, es[1:])):
                continue
            st0 = ed.validate(score).get(m.number)
            saved = [(e, e.voice_no) for e in es]
            v0 = es[0].voice_no
            for e in es:
                e.voice_no = v0
            st = ed.validate(score).get(m.number)
            ok = st and st[0] in ("ok", "anacrusis", "time_change")
            if not ok and st and st[0] == "over":
                for e in es:
                    if e.kind == "note" and e.duration_base == 4 and not e.dotted and \
                            getattr(e, "beam_group", -1) == -1 and \
                            (_flag_strokes(gray, e, il) >= 1 or _beam_at_stem(gray, e, il)):
                        e.duration_base = 8
                        st = ed.validate(score).get(m.number)
                        if st and st[0] in ("ok", "anacrusis", "time_change"):
                            ok = True
                            out.append(f"{m.number}마디 4분→8분(꼬리가 있음)")
                            break
                        e.duration_base = 4
            if not ok and st and st[0] == "under" and blobs:
                # [v4.61] 한 줄로 모으니 모자라면, Audiveris가 찾고 악보에 안 넣은 머리로 채워 본다(실수 5마디:
                # E8은 1성부, 나머지는 2성부로 갈렸고 끝의 16분 둘이 빠짐)
                msg_ = recover_dropped_notes(score, blobs, gray, staff_groups, only=m.number)
                st = ed.validate(score).get(m.number)
                ok = bool(msg_) and st and st[0] in ("ok", "anacrusis", "time_change")
                if ok:
                    out += msg_
            if ok:
                out.append(f"{m.number}마디 갈라진 성부를 한 성부로")
            else:
                for e, v in saved:
                    e.voice_no = v
    return out


def detect_brackets(gray, staff_groups, staff_left):
    """[v4.50] 줄 머리의 대괄호([) — 보표가 둘 이상인 줄에서, 오선 시작 바로 왼쪽에 첫 보표 맨 윗줄부터 끝 보표
    맨 아랫줄까지 이어지는 굵은 세로 획이 있으면 그 줄 번호를 모은다(메기고 받는 소리·합창 악보).
    Audiveris는 BRACKET으로 읽지만 MusicXML에는 적지 않는다."""
    out = set()
    H, W = gray.shape[:2]
    for ln, grp in (staff_groups or {}).items():
        if len(grp) < 2:
            continue
        xl = (staff_left or {}).get(ln)
        if xl is None:
            continue
        il = (grp[0][4] - grp[0][0]) / 4.0
        y0, y1 = int(grp[0][0]), int(grp[-1][4])
        xa, xb = int(max(0, xl - 1.8 * il)), int(max(0, xl - 0.12 * il))
        if xb - xa < 3 or y1 - y0 < 4 * il:
            continue
        reg = gray[y0:y1 + 1, xa:xb] < 140
        cov = reg.mean(axis=0)                           # 세로줄마다 잉크 비율
        thick = int((cov > 0.93).sum())
        if thick >= max(3, 0.2 * il):
            out.add(ln)
    return out


def detect_part_brackets(score, gray, staff_groups, staff_left):
    """[v10.02] 줄의 일부 보표만 묶은 대괄호(남촌: 노래 두 보표만, 피아노는 중괄호) → 그 줄 첫 마디의 bracket_span = (첫 보표, 끝 보표)."""
    H, W = gray.shape[:2]
    n = 0
    for ln, grp in (staff_groups or {}).items():
        xl = (staff_left or {}).get(ln)
        ms = [m for m in score.measures if m.system == ln]
        if len(grp) < 3 or xl is None or not ms or ln in (getattr(score, "bracket_systems", None) or ()):
            continue
        il = (grp[0][4] - grp[0][0]) / 4.0
        xa, xb = int(max(0, xl - 1.8 * il)), int(max(0, xl - 0.12 * il))
        best = None
        for i in range(len(grp) - 1):
            for j in range(i + 1, len(grp)):
                y0, y1 = int(grp[i][0]), int(grp[j][4])
                if xb - xa < 3 or y1 - y0 < 4 * il:
                    continue
                cov = (gray[y0:y1 + 1, xa:xb] < 140).mean(axis=0) > 0.93
                if int(cov.sum()) >= max(3, 0.2 * il) and (best is None or j - i > best[1] - best[0]):
                    best = (i, j)
        if best:
            min(ms, key=lambda m: m.number).bracket_span = (best[0] + 1, best[1] + 1)
            n += 1
    return n


def drop_flag_arcs(score, staff_groups):
    """[v4.50] 8분음표 꼬리를 이음줄로 읽은 것 지우기 — 곡선이 시작 음의 기둥 끝에서 시작해 꼬리처럼 한쪽으로
    1칸 가까이 내려(아래 기둥이면 올라)간다(이어도 사나 9·11마디). 진짜 이음줄은 양 끝 높이가 비슷하거나
    끝 음 쪽으로 기울 뿐 기둥 끝에 붙어 시작하지 않는다. 지운 개수."""
    n = 0
    for a in list(score.arcs):
        c = getattr(a, "src_curve", None)
        s = a.start
        st = getattr(s, "src_stem", None)
        if not c or not st or not s.src_bbox or getattr(a, "auto_added", False):
            continue
        m = next((m_ for m_ in score.measures if s in m_.elements), None)
        grp = (staff_groups or {}).get(m.system) if m else None
        if not grp or s.staff_no - 1 >= len(grp):
            continue
        il = (grp[s.staff_no - 1][4] - grp[s.staff_no - 1][0]) / 4.0
        sx, top, bot = st
        hy = s.src_bbox[1] + s.src_bbox[3] / 2.0
        up = hy > (top + bot) / 2.0
        # 꼬리는 기둥 끝 '안쪽'(위 기둥이면 끝보다 아래)에서 시작한다 — 진짜 이음줄은 기둥 끝 바깥(위)에서 시작한다
        if up and a.above and abs(c[0] - sx) < 0.5 * il and top + 0.2 * il < c[1] < top + 1.5 * il \
                and c[7] - c[1] > 0.8 * il:
            pass
        elif (not up) and (not a.above) and abs(c[0] - sx) < 0.5 * il and bot - 1.5 * il < c[1] < bot - 0.2 * il \
                and c[1] - c[7] > 0.8 * il:
            pass
        else:
            continue
        score.arcs.remove(a)
        if a.kind == "tie":
            s.tie_start = False
            a.stop.tie_stop = False
        else:
            s.slur_start = False
            a.stop.slur_stop = False
        n += 1
    return n


def detect_staff_tails(score, gray, staff_groups, barlines):
    """[v6.74] 줄의 마지막 마디선 뒤로 오선이 더 이어지고 그 토막에 기호(다음 줄에서 바뀔 조표·박자표의 예고)가
    있는 줄 → score.staff_tail = {줄: 오선 끝 x}. 무엇을 그릴지는 그리는 쪽이 다음 마디의 조표·박자 바뀜을 보고 정한다
    (천 개의 바람이 되어 48마디 뒤 ♮·♯♯♯♯, 56마디 뒤 4/4)."""
    H, W = gray.shape[:2]
    out = {}
    tf = getattr(score, "tail_final", None) or {}
    for sid, grp in (staff_groups or {}).items():
        bl = sorted((barlines or {}).get(sid, []))
        if not bl or not grp or sid in tf:
            continue
        ys = grp[0]
        il = (ys[4] - ys[0]) / 4.0
        xb = int(bl[-1])
        y0 = int(ys[0])
        row = (gray[max(0, y0 - 2):y0 + 3, xb:min(W, xb + int(14 * il))] < 140).any(axis=0)
        end, gap = 0, 0
        for i, v in enumerate(row):
            if v:
                end, gap = i, 0
            else:
                gap += 1
                if gap > 0.4 * il:
                    break
        if end < 1.5 * il:
            continue
        a, b_ = int(xb + 0.7 * il), int(xb + end - 0.2 * il)
        body = gray[int(ys[0] + 0.15 * il):int(ys[4] - 0.15 * il), a:b_] < 140
        if not body.size:
            continue
        rows_ = body.mean(axis=1) < 0.7                       # 오선 줄은 빼고
        if rows_.any() and body[rows_].mean() > 0.04:
            out[sid] = float(xb + end)
    score.staff_tail = out
    return out


def snap_measure_rests(score, gray, staff_groups):
    """[v6.74] 온마디 쉼표(그 보표에 혼자 있는 온쉼표)의 자리를 원본 잉크에 맞춘다. Audiveris가 쉼표는 읽었지만
    자리를 마디 앞쪽으로 적어 둔 경우(천 개의 바람이 되어 57마디: 조표·박자표가 있는 줄 첫 마디) 편집 악보의
    쉼표가 원본과 다른 곳에 그려져 빨강·파랑 테두리가 함께 떴다. 적힌 자리에 잉크가 없고 같은 높이의 마디 안
    다른 곳에 쉼표 크기의 검은 네모가 있으면 그리로 옮긴다. 반환: 옮긴 수."""
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        b = getattr(m, "_src_bounds", None)
        if not b or b[1] >= 10 ** 8:
            continue
        by_sn = {}
        for e in m.elements:
            by_sn.setdefault(e.staff_no, []).append(e)
        for sn, es in by_sn.items():
            if len(es) != 1 or es[0].kind != "rest" or es[0].duration_base != 1 or not es[0].src_bbox:
                continue
            e = es[0]
            x, y, w, h = e.src_bbox
            y0, y1 = int(max(0, y)), int(min(H, y + h))
            if y1 - y0 < 2 or w < 3:
                continue
            here = gray[y0:y1, int(max(0, x)):int(min(W, x + w))] < 140
            if here.size and here.mean() > 0.6:
                continue                                   # 적힌 자리에 쉼표가 있다
            xa, xb = int(max(0, b[0] + w)), int(min(W, b[1] - 0.5 * w))
            if xb - xa < w:
                continue
            col = (gray[y0:y1, xa:xb] < 140).mean(axis=0) > 0.8
            best, i = None, 0
            while i < len(col):
                if col[i]:
                    j = i
                    while j + 1 < len(col) and col[j + 1]:
                        j += 1
                    if 0.6 * w <= (j - i + 1) <= 1.6 * w:
                        c = xa + (i + j) / 2.0
                        if best is None or abs(c - (b[0] + b[1]) / 2.0) < abs(best - (b[0] + b[1]) / 2.0):
                            best = c
                    i = j + 1
                else:
                    i += 1
            if best is None:
                continue
            nx = best - w / 2.0
            e.src_bbox = (nx, y, w, h)
            e.src_x = nx + (e.src_x - x if e.src_x else 0)
            n += 1
    return n


def wedges_from_omr(score, omr_path, staff_groups, sheet=1):
    """[v6.73] Audiveris가 .omr에는 읽어 두었지만 MusicXML로 내보내며 시작(또는 끝)을 빠뜨린 쐐기(크레셴도·디크레셴도)를
    되살린다(숲속을 걸어요 10~11마디: .omr에는 신뢰도 0.74로 있는데 MusicXML에는 '끝'만 있어 통째로 빠짐).
    .omr의 쐐기 자리와 겹치는 쐐기가 편집 악보에 없으면, 그 줄에서 양 끝에 가장 가까운 음에 건다."""
    from score.model import Hairpin
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return []
    out = []
    for el in root.iter("wedge"):
        b = el.find("bounds")
        if b is None or float(el.get("grade") or 0) < 0.5:
            continue
        x, y, w, h = (float(b.get(k)) for k in ("x", "y", "w", "h"))
        cy = y + h / 2.0
        best = None
        for sid, grp in (staff_groups or {}).items():
            for si, ys in enumerate(grp):
                il = (ys[4] - ys[0]) / 4.0
                d = 0 if ys[0] <= cy <= ys[4] else min(abs(cy - ys[0]), abs(cy - ys[4]))
                if d <= 6.0 * il and (best is None or d < best[0]):
                    best = (d, sid, si + 1, il)
        if best is None or w < 2.0 * best[3]:
            continue
        _d, sid, sn, il = best
        if any(hp.x1 is not None and hp.x2 is not None and hp.y is not None and abs(hp.y - cy) <= 3.0 * il
               and min(hp.x2, x + w) - max(hp.x1, x) > 0.5 * min(w, hp.x2 - hp.x1)
               for hp in score.hairpins):
            continue
        notes = [(e, e.src_bbox[0] + e.src_bbox[2] / 2.0) for m in score.measures if m.system == sid
                 for e in m.elements if e.src_bbox and e.staff_no == sn and not e.is_grace]
        if len(notes) < 2:
            continue
        a = min(notes, key=lambda t: abs(t[1] - x))[0]
        c = min(notes, key=lambda t: abs(t[1] - (x + w)))[0]
        if a is c:
            continue
        kind = "cresc" if (el.get("shape") or "").upper().startswith("CRESC") else "decresc"
        score.hairpins.append(Hairpin(start=a, stop=c, kind=kind, auto=True, x1=x, x2=x + w, y=cy, h=h))
        out.append(f"Audiveris가 읽고도 내보내지 않은 {'크레셴도' if kind == 'cresc' else '디크레셴도'} 쐐기를 넣었습니다")
    return out


def dot_offsets_from_omr(score, omr_path, sheet=1):
    """[v6.83] 점음표의 점 가로 자리를 원본(.omr의 AUGMENTATION_DOT)에서 가져와 e.dot_dx(머리 가운데 → 점 가운데,
    원본 화소)로 적는다. 편집 악보가 점을 머리에 붙여 그려 원본과 어긋나 보였다(그대를 사랑해: 점 34곳)."""
    if not omr_path:
        return 0
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return 0
    dots = []
    for el in root.iter():
        if el.get("shape") != "AUGMENTATION_DOT":
            continue
        b = el.find("bounds")
        if b is None:
            continue
        dots.append((float(b.get("x")) + float(b.get("w")) / 2.0, float(b.get("y")) + float(b.get("h")) / 2.0))
    if not dots:
        return 0
    n = 0
    for m in score.measures:
        for e in m.elements:
            if not e.dotted or not e.src_bbox or e.kind != "note":
                continue
            x, y, w, h = e.src_bbox
            il = h / 0.95 if h else 20.0
            hx, hy = x + w / 2.0, y + h / 2.0
            c = [(dx, dy) for dx, dy in dots if x + w <= dx <= x + w + 2.2 * il and abs(dy - hy) <= 0.85 * il]
            if c:
                dx, _dy = min(c, key=lambda t: t[0])
                e.dot_dx = dx - hx
                n += 1
    return n


def staccato_from_omr(score, omr_path, staff_groups, sheet=1):
    """[v6.83] Audiveris가 스타카토 점을 찾았지만 어느 화음에도 잇지 않아 MusicXML에서 빠진 것을 붙인다
    (노래로 배우는 음악사 3쪽 '요술피리': 마름모 리듬 성부 위의 점 30여 개). 점 바로 위·아래(0.3~1.5칸)에
    같은 세로 자리(머리 폭 안)의 음표 머리가 있으면 그 음에 붙인다. 이미 스타카토가 있는 음은 건너뛴다."""
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return []
    dots = []
    for el in root.iter():
        if el.get("shape") not in ("STACCATO", "STACCATISSIMO", "STACCATISSIMO_BELOW", "STACCATO_BELOW"):
            continue
        b = el.find("bounds")
        if b is None or float(el.get("grade") or 0) < 0.7:
            continue
        kind = "staccato" if el.get("shape").startswith("STACCATO") else "staccatissimo"
        dots.append((float(b.get("x")) + float(b.get("w")) / 2.0, float(b.get("y")) + float(b.get("h")) / 2.0, kind))
    if not dots:
        return []
    notes = [(e, e.src_bbox) for m in score.measures for e in m.elements
             if e.kind == "note" and e.src_bbox and not e.is_grace]
    ils = [(g[4] - g[0]) / 4.0 for gs in (staff_groups or {}).values() for g in gs]
    il = float(np.median(ils)) if ils else 20.0
    done = 0
    for cx, cy, kind in dots:
        best = None
        for e, (x, y, w, h) in notes:
            hx_ = x + w / 2.0
            if abs(cx - hx_) > 0.6 * il:
                continue
            hy = y + h / 2.0
            gap = abs(cy - hy)
            # 머리 바로 옆(0.3~1.5칸) 또는 기둥 끝(빔) 너머(4.5칸 안 — 빔 쪽에 찍은 점)
            if 0.3 * il <= gap <= 4.5 * il:
                sc_ = abs(cx - hx_) + 0.2 * gap
                if best is None or sc_ < best[0]:
                    best = (sc_, e, hx_, hy)
        if best is None:
            continue
        _g, e, hx, hy = best
        if any(a_.get("kind") in ("staccato", "staccatissimo") for a_ in (e.articulations or [])):
            continue
        e.articulations = list(e.articulations or []) + [{"kind": kind, "above": cy < hy, "dx": cx - hx, "dy": cy - hy}]
        done += 1
    return [f"Audiveris가 읽고도 음표에 잇지 않은 스타카토 {done}개를 붙였습니다"] if done else []


def orphan_rests_from_omr(score, omr_path, staff_groups, sheet=1):
    """[v6.83] Audiveris가 쉼표로 읽었지만 마디에 넣지 않은 쉼표(MusicXML에 없음)로 모자란 마디를 채운다
    (노래로 배우는 음악사 3쪽 100·102마디 아래 성부의 8분쉼표). 마디가 '부족'이고, 쉼표 자리가 그 마디 안이며,
    쉼표 길이만큼 모자란 성부가 하나뿐일 때만 넣는다(넣은 뒤 마디가 맞아야 남긴다)."""
    from score import editing as ed
    from score.model import Element
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return []
    base_of = {"EIGHTH_REST": 8, "QUARTER_REST": 4, "16TH_REST": 16, "HALF_REST": 2}
    rests = []
    for el in root.iter():
        sh = el.get("shape")
        if sh not in base_of:
            continue
        b = el.find("bounds")
        if b is None or float(el.get("grade") or 0) < 0.6:
            continue
        if float(b.get("w")) < 0.3 * float(b.get("h")) and base_of[sh] != 2:
            continue                                       # [v9.72] 기둥 조각(폭 4·높이 26)을 쉼표로 읽은 것 — 지운 것을 되살리지 않는다(도레미송 9마디)
        rests.append((float(b.get("x")), float(b.get("y")), float(b.get("w")), float(b.get("h")), base_of[sh]))
    if not rests:
        return []
    have = [e.src_bbox for m in score.measures for e in m.elements if e.kind == "rest" and e.src_bbox]
    st = ed.validate(score)
    out = []
    good = ("ok", "anacrusis", "time_change")
    _nums = [mm.number for mm in score.measures]
    by_m = {}
    for x, y, w, h, base in rests:
        if any(abs(x - bx) <= 6 and abs(y - by) <= 6 for bx, by, _w, _h in have):
            continue
        cx, cy = x + w / 2.0, y + h / 2.0
        line = sn = None
        for sid, grp in (staff_groups or {}).items():
            for si, ys in enumerate(grp):
                il_ = (ys[4] - ys[0]) / 4.0
                if ys[0] - 3.5 * il_ <= cy <= ys[4] + 3.5 * il_:
                    line, sn = sid, si + 1
        if line is None:
            continue
        m = next((mm for mm in score.measures if mm.system == line and getattr(mm, "_src_bounds", None)
                  and mm._src_bounds[0] <= cx <= mm._src_bounds[1]), None)
        if m is None or (st.get(m.number) or ("",))[0] != "under":
            continue
        if m.number in (min(_nums), max(_nums)) or m.end_barline in ("double", "final", "repeat_end"):
            continue          # 못갖춘마디·끝마디·단락 끝은 짧은 게 정상일 수 있다(오 내 사랑 끝마디에 쉼표를 넣어 1마디가 '부족'이 됨)
        by_m.setdefault((m.number, sn), []).append((x, y, w, h, base))

    def _vtot(es):
        seen, t = set(), 0.0
        for q in es:
            if q.chord_group not in (None, -1):
                if q.chord_group in seen:
                    continue
                seen.add(q.chord_group)
            t += q.quarter_length()
        return t

    import itertools
    for (num, sn), rs in sorted(by_m.items()):
        m = next(mm for mm in score.measures if mm.number == num)
        if (ed.validate(score).get(num) or ("",))[0] != "under" or len(rs) > 4:
            continue
        cap = ed._capacity_of(score, m)
        voices = {}
        for e in m.elements:
            if e.staff_no == sn and not e.is_grace:
                voices.setdefault(e.voice_no, []).append(e)
        # [v7.00] 쉼표 여럿(102마디: 앞·뒤 8분쉼표)과, 음 하나가 다른 성부 번호로 떨어져 나간 경우(100마디)도
        subsets = [c for k in range(len(rs), 0, -1) for c in itertools.combinations(rs, k)]
        done = False
        for sub in subsets:
            dur = sum(4.0 / r[4] for r in sub)
            plans = []
            for v, es in voices.items():
                if abs(cap - _vtot(es) - dur) < 1e-6:
                    plans.append((v, None))
                for w_, es2 in voices.items():
                    if w_ != v and len(es2) == 1 and len(es) >= 2 and abs(cap - _vtot(es) - _vtot(es2) - dur) < 1e-6:
                        plans.append((v, w_))
            if len({p_[0] for p_ in plans}) != 1:
                continue
            v, w_ = sorted(plans, key=lambda p_: p_[1] is not None)[0]
            moved = []
            if w_ is not None:
                for q in voices[w_]:
                    q.voice_no = v
                    moved.append(q)
            added = []
            for x, y, w, h, base in sub:
                el = Element(kind="rest", duration_base=base, dotted=False)
                el.voice_no, el.staff_no = v, sn
                el.src_bbox = (x, y, w, h)
                el.src_x = x
                pos = sum(1 for e in m.elements if e.src_bbox and e.src_bbox[0] < x)
                m.elements.insert(pos, el)
                added.append(el)
            if (ed.validate(score).get(num) or ("",))[0] in good:
                out.append(num)
                done = True
                break
            for el in added:
                m.elements.remove(el)
            for q in moved:
                q.voice_no = w_
        if done:
            continue
    return [f"Audiveris가 읽고도 마디에 넣지 않은 쉼표로 {len(out)}마디를 채웠습니다: " +
            ", ".join(str(n) for n in out[:8])] if out else []


def breath_marks_from_omr(score, omr_path, staff_groups, sheet=1):
    """[v4.51] Audiveris가 읽은 숨표(BREATH_MARK)를 그 앞 음표에 붙인다. 원본 그림에서 찾는 recover_breath_marks는
    '혼자 떨어진 쉼표 모양'만 받아서 기둥·꼬리 옆에 붙은 숨표를 놓쳤다(이어도 사나: 6개 중 1개만).
    Audiveris는 숨표를 MusicXML에 적지 않지만 .omr에는 위치가 있다."""
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return []
    marks = []
    for el in root.iter("breath-mark"):
        b = el.find("bounds")
        if b is None or float(el.get("grade") or 0) < 0.5:
            continue
        marks.append((float(b.get("x")) + float(b.get("w")) / 2.0, float(b.get("y")) + float(b.get("h")) / 2.0))
    done = 0
    for cx, cy in marks:
        best = None
        for sid, grp in (staff_groups or {}).items():
            for si, ys in enumerate(grp):
                il = (ys[4] - ys[0]) / 4.0
                if ys[0] - 3.0 * il <= cy <= ys[4] + 1.0 * il:
                    d = 0 if ys[0] <= cy <= ys[4] else min(abs(cy - ys[0]), abs(cy - ys[4]))
                    if best is None or d < best[0]:
                        best = (d, sid, si + 1, il)
        if best is None:
            continue
        _d, sid, sn, il = best
        notes = [(e, e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0)
                 for m in score.measures if m.system == sid for e in m.elements
                 if e.kind == "note" and e.src_bbox and e.staff_no == sn and not e.is_grace]
        left = [t for t in notes if 0 < cx - t[1] <= 40.0 * il]
        if not left:
            continue
        e, hx, hy = max(left, key=lambda t: t[1])
        if any(a_.get("kind") == "breath" for a_ in (e.articulations or [])):
            continue
        e.articulations = list(e.articulations or []) + [{"kind": "breath", "above": True, "dx": cx - hx, "dy": cy - hy}]
        done += 1
    return [f"숨표(,) {done}개를 넣었습니다(Audiveris가 읽은 자리)"] if done else []


def drop_rests_on_stems(score, staff_groups):
    """[v4.51] 음표 기둥·꼬리 위에 겹쳐 읽힌 가짜 쉼표 지우기(실사용: 이어도 사나 11마디, 원본에 없는 4분쉼표).
    Audiveris가 X 머리 8분음표의 기둥 윗부분(꼬리 시작)을 4분쉼표(QUARTER_REST, 폭 4px·높이 26px)로 읽고, 그 꼬리를
    빼앗긴 다음 음표를 4분으로 적었다. 같은 보표 음표의 기둥 x가 쉼표 상자 안을 지나고 세로로도 기둥과 겹치면 후보:
    ① 폭이 0.4칸보다 좁으면(진짜 쉼표 모양일 수 없음) 바로 지운다. ② 아니면 마디가 넘칠 때, 지워서 맞을 때만 지운다.
    뒤따르는 flatten_sequential_voices가 성부를 한 줄로 모으고 꼬리가 보이는 4분음표를 8분으로 고친다."""
    from score import editing as _ed
    removed = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        cap = _ed._capacity_of(score, m)
        for r in [e for e in m.elements if e.kind == "rest" and e.src_bbox]:
            if r.staff_no - 1 >= len(grp):
                continue
            il = (grp[r.staff_no - 1][4] - grp[r.staff_no - 1][0]) / 4.0
            rx, ry, rw, rh = r.src_bbox
            hit = None
            for n in m.elements:
                st = getattr(n, "src_stem", None)
                if n.kind != "note" or not st or n.staff_no != r.staff_no:
                    continue
                sx, t, b = st
                if rx - 0.2 * il <= sx <= rx + rw + 0.2 * il and min(b, ry + rh) - max(t, ry) > 0.5 * rh:
                    hit = n
                    break
            if hit is None:
                continue
            if rw < 0.4 * il:
                m.elements.remove(r)
                removed += 1
                continue
            if _ed.measure_status(m, cap) != "over":
                continue
            idx_ = m.elements.index(r)
            m.elements.remove(r)
            if _ed.measure_status(m, cap) == "ok":
                removed += 1
                continue
            m.elements.insert(idx_, r)
    return [f"음표 기둥에 겹쳐 읽힌 쉼표 {removed}개를 지웠습니다"] if removed else []



def drop_inkless_arcs(score, gray, staff_groups):
    """[v9.50] 원본에 선이 없는 이음줄(성가 452번 14마디: 코드 글자 C의 위 획을 이음줄로 읽어 음 넷을 덮는 호) — 곡선을 따라
    0.3칸 안에 가는 잉크가 있는 점이 35%도 안 되면 지운다. 반환: 지운 수."""
    H, W = gray.shape[:2]
    n = 0
    sys_of = {id(e): m.system for m in score.measures for e in m.elements}
    for a in list(score.arcs):
        c = getattr(a, "src_curve", None)
        s = a.start
        grp = (staff_groups or {}).get(sys_of.get(id(s))) if s is not None else None
        if not c and grp and a.kind == "slur" and a.stop is not None and s.src_bbox and a.stop.src_bbox \
                and sys_of.get(id(a.stop)) == sys_of.get(id(s)) and len(grp) == 1 and not getattr(a, "src_poly", None) \
                and getattr(a, "src_curve_a", None) is None and getattr(a, "src_curve_b", None) is None \
                and not s.is_grace and not a.stop.is_grace:
            # 원본 곡선을 끝내 못 찾은 이음줄: 두 음 사이 위·아래에 길고 가는 선이 하나도 없으면 원본에 없는 것이다
            ys = grp[0]
            il = (ys[4] - ys[0]) / 4.0
            xa, xb = int(s.src_bbox[0]), int(a.stop.src_bbox[0] + a.stop.src_bbox[2])
            if xb - xa >= 4.0 * il:
                ya, yb = int(max(0, ys[0] - 5 * il)), int(min(H, ys[4] + 5 * il))
                r = (gray[ya:yb, xa:xb] < 160).astype(np.uint8)
                for ly in ys:
                    r_0, r_1 = int(round(ly - ya)) - max(1, int(0.1 * il)), int(round(ly - ya)) + max(1, int(0.1 * il))
                    k = (r[r_0 - 1] == 0) & (r[r_1 + 1] == 0)
                    r[r_0:r_1 + 1, k] = 0
                th = cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((max(3, int(0.42 * il)), 1), np.uint8))
                _n, _l, st, _c = _ccs(cv2.subtract(r, th), 8)
                if not any(st[j][2] >= 0.3 * (xb - xa) for j in range(1, _n)):
                    score.arcs.remove(a)
                    n += 1
            continue
        if not c or not grp or s.staff_no - 1 >= len(grp):
            continue
        ys = grp[s.staff_no - 1]
        il = (ys[4] - ys[0]) / 4.0
        if abs(c[6] - c[0]) < 3.0 * il:
            continue
        hit = tot = 0
        for i in range(2, 39):
            t = i / 40.0
            u = 1 - t
            x = u ** 3 * c[0] + 3 * u * u * t * c[2] + 3 * u * t * t * c[4] + t ** 3 * c[6]
            y = u ** 3 * c[1] + 3 * u * u * t * c[3] + 3 * u * t * t * c[5] + t ** 3 * c[7]
            xi = int(round(x))
            ya, yb = int(max(0, y - 0.45 * il)), int(min(H, y + 0.45 * il))
            if not 0 <= xi < W or yb - ya < 3:
                continue
            tot += 1
            hit += bool((gray[ya:yb, xi] < 160).any())
        if tot >= 20 and hit < 0.35 * tot:
            score.arcs.remove(a)
            if a.kind == "tie":
                a.start.tie_start = False
                if a.stop is not None:
                    a.stop.tie_stop = False
            n += 1
    return n


def mark_printed_rests(score, gray):
    """[v9.50] 원본에 또렷이 찍힌 2분·온쉼표에 표시 — 두 성부 악보의 혼자뿐인 쉼표를 '유령'으로 네모 치지 않게. 반환: 수."""
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        for e in m.elements:
            if e.kind != "rest" or not e.src_bbox or getattr(e, "synthetic", False):
                continue
            x, y, w, h = [int(v) for v in e.src_bbox]
            r = gray[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
            if r.size and (r < 140).mean() >= (0.7 if e.duration_base in (1, 2) else 0.25):
                e.rest_in_print = True
                n += 1
    return n


def link_grace_beams(score, gray, staff_groups):
    """[v9.50] 빔으로 묶인 꾸밈음(오 내 사랑 22·23·26마디: 16분 둘) — 낱낱의 꼬리와 빗금으로 그리던 것을 원본에 두 기둥을 잇는
    빔이 있으면 묶고, 빗금 없이 그린다. 반환: 묶은 수."""
    nxt = max([e.beam_group for m in score.measures for e in m.elements
               if getattr(e, "beam_group", None) is not None] + [0]) + 1
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        gs = sorted((e for e in m.elements if e.is_grace and e.kind == "note" and e.src_bbox and e.staff_no - 1 < len(grp)),
                    key=lambda e: (e.staff_no, e.src_bbox[0]))
        for a, b in zip(gs, gs[1:]):
            if a.staff_no != b.staff_no or b.beam_group not in (-1, None):
                continue
            ys = grp[a.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            if not 0.6 * il < b.src_bbox[0] - a.src_bbox[0] < 2.6 * il:
                continue
            for e in (a, b):
                if not getattr(e, "src_stem", None):
                    e.src_stem = _find_stem(gray, e.src_bbox, 0.8 * il)
            if not a.src_stem or not b.src_stem:
                continue
            lv = _pair_beam_levels(gray, a, b, 0.68 * il)
            if not lv:
                continue
            g = a.beam_group
            if g in (-1, None):
                g, nxt = nxt, nxt + 1
            for e in (a, b):
                e.beam_group, e.grace_plain, e.duration_base = g, True, 8
            if a.beam_group == g and not getattr(a, "src_beams", None):
                a.src_beams = b.src_beams = None
            _snap_tips_to_beam(gray, a, b, 0.68 * il)      # 바깥 빔의 원본 자리
            for e in (a, b):
                e.duration_base = max(8, 4 * 2 ** lv)
            n += 1
    return n


def drop_staffline_arcs(score, gray, staff_groups):
    """[v4.53] 오선 줄 한 토막을 이음줄로 읽은 것 지우기(실사용: 그대를 사랑해 2마디 — 회색 1px 오선을 Audiveris가
    SLUR_ABOVE(높이 8px, 길이 14칸)로 읽어 G에서 다음 마디 E까지 납작한 줄이 그려짐).
    곡선을 따라 점을 찍어, 각 점 위아래 0.4칸에 '오선 줄 밖' 잉크가 있는지 본다. 진짜 이음줄은 오선 사이를 지나므로
    대부분의 점에 오선 밖 잉크가 있다. 4칸보다 긴 곡선에서 오선 밖 잉크가 있는 점이 40% 미만이면 지운다(기둥·꼬리를 가로지르는 점은 오선 밖 잉크로 셈). 지운 개수."""
    H, W = gray.shape[:2]
    n = 0
    for a in list(score.arcs):
        c = getattr(a, "src_curve", None)
        s = a.start
        if not c or not s or getattr(a, "auto_added", False):
            continue
        m = next((m_ for m_ in score.measures if s in m_.elements), None)
        grp = (staff_groups or {}).get(m.system) if m else None
        if not grp or s.staff_no - 1 >= len(grp):
            continue
        ys = grp[s.staff_no - 1]
        il = (ys[4] - ys[0]) / 4.0
        if abs(c[6] - c[0]) < 4 * il:
            continue
        x1, y1, c1x, c1y, c2x, c2y, x2, y2 = c
        lines = []
        for k in range(-6, 11):                     # 오선 + 위아래 덧줄 자리
            lines.append(ys[0] + k * il)
        off_hits, total = 0, 0
        for i in range(1, 20):
            t = i / 20.0
            u = 1 - t
            x = u ** 3 * x1 + 3 * u * u * t * c1x + 3 * u * t * t * c2x + t ** 3 * x2
            y = u ** 3 * y1 + 3 * u * u * t * c1y + 3 * u * t * t * c2y + t ** 3 * y2
            xi = int(round(x))
            ya, yb = int(max(0, y - 0.4 * il)), int(min(H, y + 0.4 * il))
            if not (0 <= xi < W) or yb - ya < 3:
                continue
            total += 1
            col = gray[ya:yb, xi] < 140
            off = False
            for r, v in enumerate(col):
                if v and all(abs((ya + r) - ly) > 2 for ly in lines):
                    off = True
                    break
            off_hits += off
        if total < 10 or off_hits >= 0.4 * total:
            continue
        score.arcs.remove(a)
        if a.kind == "tie":
            s.tie_start = False
            a.stop.tie_stop = False
        else:
            s.slur_start = False
            a.stop.slur_stop = False
        n += 1
    return n


def drop_tiny_slurs(score, omr_path, staff_groups, sheet=1):
    """[v4.54] 작은 조각을 이음줄로 읽은 것 지우기(실사용: 그대를 사랑해 6·13·14마디 — 빔 모서리·가사 글자 획을
    Audiveris가 폭 1칸 남짓, 신뢰도 0.36~0.45의 SLUR로 읽어 16분음표 둘 사이·음표 아래에 작은 호가 그려짐).
    이음줄 자리(시작 음 ~ 끝 음 x 범위)에 걸친 Audiveris 이음줄이 모두 '폭 1.3칸 미만이고 신뢰도 0.5 미만'이면 지운다.
    걸친 것이 하나도 없거나 하나라도 크거나 믿을 만하면 둔다. 지운 개수."""
    if not omr_path:
        return 0
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return 0
    inters = []
    for el in root.iter("slur"):
        b = el.find("bounds")
        if b is None:
            continue
        inters.append((float(b.get("x")), float(b.get("y")), float(b.get("w")), float(b.get("h")),
                       float(el.get("grade") or 0)))
    if not inters:
        return 0
    n = 0
    for a in list(score.arcs):
        s, e = a.start, a.stop
        if a.kind != "slur" or getattr(a, "auto_added", False) or not s.src_bbox or not e.src_bbox:
            continue
        m = next((m_ for m_ in score.measures if s in m_.elements), None)
        grp = (staff_groups or {}).get(m.system) if m else None
        if not grp or s.staff_no - 1 >= len(grp):
            continue
        ys = grp[s.staff_no - 1]
        il = (ys[4] - ys[0]) / 4.0
        x0 = min(s.src_bbox[0], e.src_bbox[0]) - 0.5 * il
        x1 = max(s.src_bbox[0] + s.src_bbox[2], e.src_bbox[0] + e.src_bbox[2]) + 0.5 * il
        if x1 - x0 > 7 * il:
            continue                                  # 긴 이음줄은 이 규칙의 대상이 아니다
        y0, y1 = ys[0] - 5 * il, ys[4] + 5 * il
        near = [it for it in inters if it[0] < x1 and it[0] + it[2] > x0 and y0 <= it[1] + it[3] / 2.0 <= y1]
        if not near:
            continue
        if all(it[2] < 1.3 * il and it[4] < 0.5 for it in near):
            score.arcs.remove(a)
            s.slur_start = False
            e.slur_stop = False
            n += 1
    return n


def drop_arcs_on_chord_names(score, omr_path, staff_groups, sheet=1):
    """[v7.21] 코드 이름 글자의 곡선을 이음줄·붙임줄로 읽은 것 지우기(성가 469번 18마디: 굵은 기울임 'G'의 윗부분을
    Audiveris가 폭 1.2칸 SLUR_ABOVE 0.51로 읽음 → 같은 높이 G4 두 음 사이라 붙임줄이 되어 코드 이름 위에 작은 호가 그려짐).
    코드 이름(harmony) 글자 자리 안에 가운데가 있는 폭 1.8칸 미만의 Audiveris 이음줄만 대상 — 그 이음줄이 걸친
    두 음 사이의 이음줄·붙임줄을 지운다. 지운 개수."""
    if not omr_path:
        return 0
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return 0
    small = []
    for el in root.iter("slur"):
        b = el.find("bounds")
        if b is not None:
            small.append((float(b.get("x")), float(b.get("y")), float(b.get("w")), float(b.get("h"))))
    if not small:
        return 0
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system)
        for e in m.elements:
            hm = getattr(e, "harmony", None)
            if not isinstance(hm, dict) or hm.get("x") is None or hm.get("y") is None or not grp \
                    or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            hx, hy = float(hm["x"]), float(hm["y"])
            nch = 1 + len(hm.get("kind_text") or "") + (1 if hm.get("alter") else 0) + (2 if hm.get("bass") else 0)
            for (x, y, w, h) in small:
                cx, cy = x + w / 2.0, y + h / 2.0
                if w >= 1.8 * il or abs(cy - hy) > 1.1 * il or not (hx - 1.0 * il <= cx <= hx + (0.9 * nch + 0.2) * il) \
                        or cy > ys[0]:
                    continue
                for a in list(getattr(score, "arcs", None) or []):
                    s_, t_ = a.start, a.stop
                    if not s_.src_bbox or not t_.src_bbox:
                        continue
                    ax0 = min(s_.src_bbox[0], t_.src_bbox[0])
                    ax1 = max(s_.src_bbox[0] + s_.src_bbox[2], t_.src_bbox[0] + t_.src_bbox[2])
                    # 그 작은 이음줄로 만든 호만 — 곡선 점이 그 자리(1칸 안)를 지나야 한다. 같은 음 사이 머리 아래의
                    # 진짜 붙임줄까지 지운 적이 있다(너에게 6곳 — 코드 이름 아래 x 범위만 보고 지움)
                    cur = list(getattr(a, "src_curve", None) or ())
                    if cur and not isinstance(cur[0], (tuple, list)):
                        cur = list(zip(cur[0::2], cur[1::2]))      # (x0, y0, x1, y1, …) 펼친 꼴
                    if cur:
                        hit_ = any(x - 0.5 * il <= px <= x + w + 0.5 * il and abs(py - cy) <= 1.0 * il
                                   for px, py in cur)
                    else:
                        hy_ = min(s_.src_bbox[1], t_.src_bbox[1])
                        hit_ = bool(getattr(a, "above", True)) and cy < hy_ - 1.5 * il
                    if not hit_ or ax1 - ax0 > 6 * il or abs(s_.src_bbox[1] - t_.src_bbox[1]) > 3 * il:
                        continue                    # 긴 호·줄을 넘는 호(너에게: 줄 끝 → 다음 줄 첫 음)는 대상이 아니다
                    if ax0 - 0.5 * il <= cx <= ax1 + 0.5 * il and (s_ is e or t_ is e or s_ in m.elements):
                        score.arcs.remove(a)
                        if a.kind == "tie":
                            s_.tie_start = False
                            t_.tie_stop = False
                        else:
                            s_.slur_start = False
                            t_.slur_stop = False
                        n += 1
                        break
    # 이음줄 객체 없이 붙임줄 표시만 남은 음(같은 음 두 개를 붙임줄로 이은 경우)
    return n


def recover_fermatas(score, gray, staff_groups, _dbg=None):
    """[v4.60] Audiveris가 놓친 늘임표를 원본에서 찾아 붙인다(실사용: 그대를 사랑해 21마디 — 노래·오른손·왼손의
    늘임표 셋 중 둘을 Audiveris가 못 읽음. .omr에도 FERMATA가 없고 붓 후보 상자로만 남음).
    오선 위·아래 3.5칸 띠에서 '활 모양' 덩어리(폭 1.2~2.8칸, 높이 0.4~1.5칸)와 그 안쪽의 점을 묶어 글꼴 늘임표와
    맞춘다(점수 0.8 이상이고 다른 글꼴 기호보다 높을 때). 가로로 1.2칸 안에 있는 같은 보표 음(또는 쉼표)에 붙인다."""
    from . import brush
    H, W = gray.shape[:2]
    done = 0
    by_sys = {}
    for m in score.measures:
        by_sys.setdefault(m.system, []).append(m)
    for sid, grp in (staff_groups or {}).items():
        for si, ys in enumerate(grp):
            il = (ys[4] - ys[0]) / 4.0
            els = [e for m in by_sys.get(sid, []) for e in m.elements
                   if e.kind in ("note", "rest") and e.src_bbox and e.staff_no == si + 1 and not e.is_grace]
            if not els:
                continue
            for above in (True, False):
                # [v9.60] 위로는 6칸까지(앞 보표에 닿지 않는 데까지) 보되 3.5칸 밖은 바로 아래에 음이 있을 때만(봄이 오면 21마디 왼손)
                prev_b = max([g_[4] for v_ in staff_groups.values() for g_ in v_ if g_[4] < ys[0]] or [0]) + 0.3 * il
                ya, yb = (int(max(0, min(ys[0] - 3.5 * il, max(ys[0] - 6.0 * il, prev_b)))), int(ys[0] - 0.1 * il)) if above else \
                    (int(ys[4] + 0.1 * il), int(min(H, ys[4] + 3.5 * il)))
                if yb - ya < il:
                    continue
                band = (gray[ya:yb] < 140).astype(np.uint8)
                n, lab, st, _c = _ccs(band, 8)
                for j in range(1, n):
                    bx, by, bw, bh, ar = (int(v) for v in st[j])
                    if above and 1.2 * il <= bw <= 2.8 * il and bh > 1.5 * il:
                        # 늘임표 점이 아래 음의 기둥 끝에 닿으면 활+점+기둥이 한 덩어리 — 아래쪽 가는 기둥을 잘라 낸다
                        comp = (lab[by:by + bh, bx:bx + bw] == j)
                        widths = comp.sum(axis=1)
                        r = bh - 1
                        while r > 0 and widths[r] <= 0.3 * il:
                            r -= 1
                        bh = r + 1
                    if not (1.2 * il <= bw <= 2.8 * il and 0.4 * il <= bh <= 1.5 * il):
                        continue
                    # 점: 활 안쪽(위 늘임표면 활 아래쪽 1.2칸 안), 활 가운데 근처의 작은 덩어리
                    cx = bx + bw / 2.0
                    dots = [k for k in range(1, n) if k != j and
                            st[k][2] <= 0.6 * il and st[k][3] <= 0.6 * il and
                            abs(st[k][0] + st[k][2] / 2.0 - cx) <= 0.35 * il and
                            ((above and by < st[k][1] <= by + bh + 0.6 * il) or
                             ((not above) and by - 0.6 * il <= st[k][1] + st[k][3] < by + bh))]
                    if dots:
                        k = dots[0]
                        x0, y0 = min(bx, st[k][0]), min(by, st[k][1])
                        x1 = max(bx + bw, st[k][0] + st[k][2])
                        y1 = max(by + bh, st[k][1] + st[k][3])
                        sub = lab[y0:y1, x0:x1]
                        ink = (sub == j) | (sub == k)
                    else:
                        # 점이 음표 기둥 끝에 닿아 한 덩어리가 된 경우(21마디 오른손): 활 상자 안의 잉크를 그대로
                        x0, x1 = bx, bx + bw
                        y0, y1 = by, by + bh
                        ink = (lab[y0:y1, x0:x1] == j)
                        # 기둥(위에서 아래 끝까지 이어지는 가는 세로줄) 걷기: 점 아래로 이어진 부분만 지운다
                        stem_cols = [c for c in range(ink.shape[1]) if ink[int(bh * 0.6):, c].all()]
                        if stem_cols and len(stem_cols) <= 0.25 * il:
                            r0 = int(bh * 0.6)
                            for c in stem_cols:
                                ink[r0:, c] = False
                        if ink[int(bh * 0.45):, int(bw * 0.35):int(bw * 0.65) + 1].sum() < 0.04 * il * il:
                            continue
                    sc = brush.match_templates(ink, il)
                    f = sc.get("fermata", 0.0)
                    other = max([v for kk, v in sc.items() if kk != "fermata"] or [0.0])
                    if _dbg is not None:
                        _dbg.append((sid, si + 1, above, x0, ya + y0, round(f, 2), round(other, 2)))
                    if f < 0.8 or f <= other:
                        continue
                    near = [e for e in els if abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) <= 1.2 * il]
                    if above and ya + y0 < ys[0] - 3.6 * il and not any(
                            0 <= min([e.src_bbox[1]] + ([e.src_stem[1]] if getattr(e, "src_stem", None) else [])) - (ya + y1) < 2.0 * il
                            for e in near):
                        continue
                    if not near:
                        # [v9.44] 마디선 위의 늘임표(성가 222·365·402번) — 마디선이 1.2칸 안이면 그 마디의 끝에 붙인다
                        bm = [q for q in by_sys.get(sid, []) if getattr(q, "_src_bounds", None)
                              and q._src_bounds[1] < 1e8 and abs(q._src_bounds[1] - cx) <= 1.2 * il]
                        if bm and f >= 0.8 and above:
                            q = min(bm, key=lambda t: abs(t._src_bounds[1] - cx))
                            fy_ = float(ya + (y0 + y1) / 2.0)
                            if not any(v.get("kind") == "bar_fermata" and abs(v["y"] - fy_) < il
                                       for v in (getattr(q, "nav", None) or [])):
                                q.nav = list(getattr(q, "nav", None) or []) + [
                                    {"kind": "bar_fermata", "x": float(cx), "y": fy_, "h": float(y1 - y0), "symbol_only": True}]
                                done += 1
                        continue
                    e = min(near, key=lambda q: abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - cx))
                    have_f = [q for q in near if getattr(q, "fermata", False)]
                    if have_f:
                        e = have_f[0]
                    else:
                        e.fermata = True
                        done += 1
                    # [v9.20] 원본에서 잰 자리(머리 가운데 기준)·방향 — 기둥이 아래인 음의 늘임표를 오선 아래에 거꾸로 그렸다
                    e.ferm_src = (float(cx - (e.src_bbox[0] + e.src_bbox[2] / 2.0)),
                                  float(ya + (y0 + y1) / 2.0 - (e.src_bbox[1] + e.src_bbox[3] / 2.0)), bool(above))
    return [f"Audiveris가 놓친 늘임표 {done}개를 원본에서 찾아 넣었습니다"] if done else []


def move_trailing_to_lower_voice(score):
    """[v4.61] 두 성부 마디에서 아래 성부의 뒷음들이 위 성부로 잘못 붙은 것 옮기기(실사용: 옹헤야 — 메기는소리(위)와
    받는소리(아래)가 한 오선에 번갈아 나오는데, Audiveris가 받는소리 'G4 A8 G8' 중 G4만 아래 성부로, A8 G8은
    위 성부로 적어 위 성부가 5박이 됨). 한 보표에 성부가 둘이고 한쪽은 넘치고 다른 쪽은 모자랄 때, 넘치는 성부에서
    모자란 성부의 첫 음보다 오른쪽에 있고 기둥 방향이 모자란 성부 첫 음과 같은 음들을 옮겨 본다. 마디가 맞을 때만
    받아들인다(아래 성부 앞쪽 쉼표는 원본이 생략한 것으로 보는 기존 관례가 처리)."""
    from score import editing as ed
    out = []

    def stem_down(e):
        st = getattr(e, "src_stem", None)
        if not st or not e.src_bbox:
            return None
        cy = e.src_bbox[1] + e.src_bbox[3] / 2.0
        return (st[2] - cy) > (cy - st[1])

    for m in score.measures:
        st0 = ed.validate(score).get(m.number)
        if not st0 or st0[0] not in ("over", "under"):      # [v7.00] 한쪽이 넘치고 한쪽이 모자라면 '부족'으로도 나온다
            continue
        for sn in sorted({e.staff_no for e in m.elements}):
            es = [e for e in m.elements if e.staff_no == sn and not e.is_grace and e.src_bbox]
            vs = sorted({e.voice_no for e in es})
            if len(vs) != 2:
                continue
            cap = ed._capacity_of(score, m)
            sums = {v: 0.0 for v in vs}
            for e in es:
                if e.chord_group != -1 and any(o is not e and o.chord_group == e.chord_group and o.voice_no == e.voice_no
                                               and id(o) < id(e) for o in es):
                    continue
                sums[e.voice_no] += e.quarter_length()
            over = [v for v in vs if sums[v] > cap + 0.01]
            under = [v for v in vs if sums[v] < cap - 0.01]
            if len(over) != 1 or len(under) != 1:
                continue
            va, vb = over[0], under[0]
            b_first = min((e for e in es if e.voice_no == vb), key=lambda e: e.src_bbox[0])
            dir_b = stem_down(b_first)
            if b_first.kind != "note" or dir_b is None:
                continue
            mv = [e for e in es if e.voice_no == va and e.kind == "note" and e.src_bbox[0] > b_first.src_bbox[0]
                  and stem_down(e) == dir_b]
            if not mv:
                continue
            for e in mv:
                e.voice_no = vb
            if (ed.validate(score).get(m.number) or ("",))[0] in ("ok", "anacrusis", "time_change"):
                out.append(f"{m.number}마디: 위 성부로 잘못 붙은 아래 성부 음 {len(mv)}개를 옮겼습니다")
                break
            # [v7.00] 옮긴 음들 뒤의 쉼표도 같은 성부의 것일 수 있다(음악사 41마디: 위 성부 '8분 4분 8분×3 4분쉼표'의
            # 뒤쪽 8분 셋과 쉼표가 아래 성부로 붙음) — 마지막 옮긴 음 오른쪽의 쉼표를 하나씩 더 옮겨 본다
            last_x = max(e.src_bbox[0] for e in mv)
            rs = sorted([e for e in es if e.voice_no == va and e.kind == "rest" and e.src_bbox[0] > last_x],
                        key=lambda e: e.src_bbox[0])
            moved_r, okk = [], False
            for r in rs:
                r.voice_no = vb
                moved_r.append(r)
                if (ed.validate(score).get(m.number) or ("",))[0] in ("ok", "anacrusis", "time_change"):
                    okk = True
                    break
            if okk:
                out.append(f"{m.number}마디: 다른 성부로 잘못 붙은 음 {len(mv)}개와 쉼표 {len(moved_r)}개를 옮겼습니다")
                break
            for e in mv + moved_r:
                e.voice_no = va
    return out


def find_hollow_heads(score, gray, staff_groups, barlines, _dbg=None):
    """[v4.70] Audiveris가 머리·기둥을 아예 못 찾은 2분음표(속 빈 머리 + 기둥)를 원본에서 찾아 '빠진 머리' 덩어리로
    돌려준다(실사용: 성가 400번 끝 마디 — 덧줄에 걸친 2분음표 도를 Audiveris가 통째로 놓침, .omr에 머리·기둥 없음).
    박자가 '부족'한 마디만 본다. 오선·덧줄을 걷어 낸 뒤 속 빈 구멍(폭 0.3~0.95칸, 높이 0.15~0.75칸)을 찾고,
    구멍을 빙 둘러 잉크가 있고(고리), 머리 오른쪽에서 위로(또는 왼쪽에서 아래로) 2.5칸 이상 기둥이 뻗을 때만. 오선 위·아래 2.6칸 안(코드
    글자·가사 글자의 구멍 제외), 기존 요소와 0.8칸 이상 떨어진 자리. 넣을지는 recover_dropped_notes가 정한다."""
    from score import editing as ed
    H, W = gray.shape[:2]
    out = []
    v = ed.validate(score)
    by_sys = {}
    for m in sorted(score.measures, key=lambda q: q.number):
        by_sys.setdefault(m.system, []).append(m)
    for sid, ms in by_sys.items():
        grp = (staff_groups or {}).get(sid) or []
        bl = sorted((barlines or {}).get(sid) or [])
        if not grp:
            continue
        xs_all = [e.src_bbox[0] for m in ms for e in m.elements if e.src_bbox]
        left0 = (min(xs_all) - 1.0 * ((grp[0][4] - grp[0][0]) / 4.0)) if xs_all else 0
        for i, m in enumerate(ms):
            st = v.get(m.number)
            if not st or st[0] != "under":
                continue
            xa = bl[i - 1] if i - 1 < len(bl) and i > 0 else left0
            xb = bl[i] if i < len(bl) else W
            for sn, ys in enumerate(grp, start=1):
                il = (ys[4] - ys[0]) / 4.0
                ya, yb = int(max(0, ys[0] - 2.6 * il)), int(min(H, ys[4] + 2.6 * il))
                x0, x1 = int(max(0, xa + 0.3 * il)), int(min(W, xb - 0.3 * il))
                if x1 - x0 < il or yb - ya < 4 * il:
                    continue
                ink = (gray[ya:yb, x0:x1] < 140).astype(np.uint8)
                k = max(5, int(1.6 * il))
                lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
                body = ink & (1 - lines)
                body = cv2.morphologyEx(body, cv2.MORPH_CLOSE,
                                        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(0.3 * il)))))
                cnts, hier = cv2.findContours(body, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                if hier is None:
                    continue
                boxes = [e.src_bbox for e in m.elements if e.src_bbox and e.staff_no == sn]
                for ci, h_ in enumerate(hier[0]):
                    if h_[3] < 0:
                        continue                       # 구멍(안쪽 윤곽)만
                    hx, hy, hw, hh = cv2.boundingRect(cnts[ci])
                    # [v7.12] 덧줄이 머리 한가운데를 지나면 덧줄을 걷은 뒤 위아래 구멍이 합쳐져 조금 커진다
                    # (하얀겨울로간다 3마디: 폭 1.08칸·높이 0.88칸) — 상한을 1.15칸·0.95칸으로
                    if not (0.3 * il <= hw <= 1.15 * il and 0.15 * il <= hh <= 0.95 * il):
                        continue
                    cx, cy = x0 + hx + hw / 2.0, ya + hy + hh / 2.0
                    if any(abs(cx - (bx + bw / 2.0)) < 0.8 * il for bx, by, bw, bh in boxes):
                        continue
                    # 고리: 구멍을 빙 둘러 잉크가 있어야 한다(16분음표 두 꼬리 사이의 구멍은 한쪽이 트여 있다 — 400번 9마디)
                    ring = 0
                    for ang in range(0, 360, 30):
                        a_ = np.deg2rad(ang)
                        hit = False
                        for dd in (0.04, 0.12, 0.2):
                            px_ = int(round(cx + (hw / 2.0 + dd * il) * np.cos(a_)))
                            py_ = int(round(cy + (hh / 2.0 + dd * il) * np.sin(a_)))
                            if 0 <= px_ < W and 0 <= py_ < H and gray[py_, px_] < 140:
                                hit = True
                                break
                        ring += hit
                    if _dbg is not None:
                        _dbg.append((m.number, int(cx), int(cy), ring))
                    if ring < 12:
                        continue
                    hb = (cx - 0.7 * il, cy - 0.5 * il, cx + 0.7 * il, cy + 0.5 * il)
                    # 기둥: 머리 오른쪽 끝에서 위로, 또는 왼쪽 끝에서 아래로
                    def run(xc, y_from, y_to):
                        xc = int(round(xc))
                        best = 0
                        for xx in range(xc - 2, xc + 3):
                            if not (0 <= xx < W):
                                continue
                            ys_ = range(int(y_from), int(y_to), -1 if y_to < y_from else 1)
                            n = 0
                            for yy in ys_:
                                if 0 <= yy < H and gray[yy, xx] < 140:
                                    n += 1
                                else:
                                    break
                            best = max(best, n)
                        return best
                    up = run(hb[2] - 0.12 * il, cy, cy - 4.0 * il)
                    dn = run(hb[0] + 0.12 * il, cy, cy + 4.0 * il)
                    # 기둥은 머리에서 시작한다 — 반대쪽으로도 길게 이어지면 머리가 아니라 기둥 옆의 구멍(꼬리 사이)
                    if up >= 2.5 * il and run(hb[2] - 0.12 * il, cy, cy + 2.0 * il) < 0.8 * il:
                        pass
                    elif dn >= 2.5 * il and run(hb[0] + 0.12 * il, cy, cy - 2.0 * il) < 0.8 * il:
                        pass
                    else:
                        continue
                    out.append({"kind": "head", "box": tuple(int(round(q)) for q in hb), "measure": m.number,
                                "staff_no": sn, "line": sid, "il": il, "hollow": True})
    return out


def drop_offstaff_rests(score, staff_groups, gray=None):
    """[v4.70] 오선 바깥 멀리 떨어진 가짜 쉼표 지우기(실사용: 성가 39번 1마디 — 'Maestoso' 글자 조각을 Audiveris가
    온쉼표로 읽어 두 성부에 넣음. 오선 맨 윗줄보다 2칸 위). 쉼표 상자가 오선에서 1.2칸 넘게 떨어져 있고, 지운 뒤
    그 마디가 맞을 때만(못갖춘마디 짝 포함) 지운다. 잉크가 거의 없는 자리의 온쉼표·2분쉼표도 같은 조건으로."""
    from score import editing as ed
    good = ("ok", "anacrusis", "time_change")
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        st0 = ed.validate(score).get(m.number)
        if not st0 or st0[0] in good:
            continue
        cands = []
        for r in m.elements:
            if r.kind != "rest" or not r.src_bbox or r.staff_no - 1 >= len(grp):
                continue
            ys = grp[r.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            x, y, w, h = r.src_bbox
            if y + h < ys[0] - 1.2 * il or y > ys[4] + 1.2 * il:
                cands.append(r)
            elif gray is not None and r.duration_base in (1, 2) and w > 0 and h > 0:
                # 잉크가 없는 자리의 온쉼표·2분쉼표(성가 39번 1마디: 박자표 C 옆 빈자리 — 다른 성부에 음표가 있음)
                sub = gray[int(y):int(y + h), int(x):int(x + w)] < 140
                for ly in ys:
                    a_, b_ = int(round(ly - 0.12 * il - y)), int(round(ly + 0.12 * il - y)) + 1
                    if b_ > 0 and a_ < sub.shape[0]:
                        sub[max(0, a_):b_, :] = False
                if sub.size and sub.mean() < 0.12:
                    cands.append(r)
        if not cands:
            continue
        saved = [(m.elements.index(r), r) for r in cands]
        for r in cands:
            m.elements.remove(r)
        if (ed.validate(score).get(m.number) or ("",))[0] in good:
            out.append(f"{m.number}마디: 오선 밖 가짜 쉼표 {len(cands)}개를 지웠습니다")
        else:
            for i, r in sorted(saved, key=lambda t: t[0]):
                m.elements.insert(i, r)
    return out


def tidy_around_added_notes(score, staff_groups, blobs):
    """[v4.81] 작은 음표를 채워 넣은 뒤 정리(실사용: 뭉게구름).
    ① Audiveris가 작은 음의 기둥·꼬리를 다른 기호로 읽은 것 지우기 — 작은 4분음표 기둥을 아래 음의 스타카티시모로
       (2마디, STACCATISSIMO 0.51), 작은 16분음표 기둥+꼬리를 다음 음의 내림표로(7마디, FLAT 0.37). 그 기호 자리에
       넣은 음(auto_added)의 머리·기둥이 있으면 기호를 지운다.
    ② 붓 후보(주황 상자) 정리 — 넣은 음의 머리·기둥·꼬리·점 자리에 남은 덩어리는 이미 설명된 잉크다.
    반환: 알림 문구 목록. blobs는 제자리에서 고친다."""
    from score.model import _alter_map
    out = []
    n_art = n_acc = 0
    zones = []                                           # (줄, 보표, x0, y0, x1, y1) — 넣은 음의 기둥·꼬리·점 자리
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        notes = [e for e in m.elements if e.kind == "note" and e.src_bbox and e.staff_no - 1 < len(grp)]
        added = [e for e in notes if getattr(e, "auto_added", False)]
        if not added:
            continue
        for o in added:
            il = (grp[o.staff_no - 1][4] - grp[o.staff_no - 1][0]) / 4.0
            x, y, w, h = o.src_bbox
            if getattr(o, "stem_dir_img", None) == "down":
                zones.append((m.system, o.staff_no, x - 0.4 * il, y - 0.3 * il, x + w + 1.3 * il, y + h + 3.8 * il))
            else:
                zones.append((m.system, o.staff_no, x - 0.3 * il, y - 3.8 * il, x + w + 1.3 * il, y + h + 0.4 * il))
        for e in notes:
            il = (grp[e.staff_no - 1][4] - grp[e.staff_no - 1][0]) / 4.0
            ex, ey, ew, eh = e.src_bbox
            ecx, ecy = ex + ew / 2.0, ey + eh / 2.0
            # ① 아티큘레이션이 넣은 음의 머리·기둥 자리에 있다
            keep = []
            for a in (e.articulations or []):
                if a.get("kind") in ("staccato", "staccatissimo", "tenuto", "accent", "marcato") and "dx" in a:
                    px, py = ecx + a.get("dx", 0.0), ecy + a.get("dy", 0.0)
                    if any(o is not e and o.staff_no == e.staff_no
                           and o.src_bbox[0] - 0.4 * il <= px <= o.src_bbox[0] + o.src_bbox[2] + 0.5 * il
                           and o.src_bbox[1] - 3.0 * il <= py <= o.src_bbox[1] + o.src_bbox[3] + 0.3 * il
                           for o in added):
                        n_art += 1
                        continue
                keep.append(a)
            if len(keep) != len(e.articulations or []):
                e.articulations = keep
            # ① 임시표 자리에 넣은 음의 머리가 있다
            if e.accidental and any(o is not e and o.staff_no == e.staff_no
                                    and ex - 1.5 * il <= o.src_bbox[0] + o.src_bbox[2] / 2.0 <= ex - 0.25 * il
                                    and abs((o.src_bbox[1] + o.src_bbox[3] / 2.0) - ecy) <= 1.3 * il for o in added):
                old = e.alter
                base = _alter_map(score.key_at(m.number)).get(e.step, 0)
                e.accidental, e.alter = None, base
                for o in notes:
                    if o is not e and (o.src_x or 0) > (e.src_x or 0) and o.staff_no == e.staff_no \
                            and o.step == e.step and o.octave == e.octave and not o.accidental and o.alter == old:
                        o.alter = base
                n_acc += 1
    if n_art or n_acc:
        out.append(f"작은 음표의 기둥·꼬리를 다른 기호로 잘못 읽은 {n_art + n_acc}곳을 지웠습니다")
    # ② 붓 후보 정리
    if blobs and zones:
        boxes = [(m.system, e.staff_no, e.src_bbox) for m in score.measures for e in m.elements
                 if e.kind == "note" and e.src_bbox]
        def explained(b):
            x0, y0, x1, y1 = b["box"]
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            ln, sn = b.get("line"), b.get("staff_no")
            if b.get("kind") == "head":
                return any(l_ == ln and s_ == sn and bx - 2 <= cx <= bx + bw + 2 and by - 2 <= cy <= by + bh + 2
                           for l_, s_, (bx, by, bw, bh) in boxes)
            return any(l_ == ln and s_ == sn and zx0 <= cx <= zx1 and zy0 <= cy <= zy1
                       for l_, s_, zx0, zy0, zx1, zy1 in zones)
        blobs[:] = [b for b in blobs if not explained(b)]
    return out


def _tuplet_bracket_hooks(ink, xa, ya, run, il):
    """[v6.72] 잇단 괄호의 양 끝 꺾쇠: 오선 위 띠(ink, 왼쪽 위 = (xa, ya))에서 묶음 첫 음 왼쪽 끝 근처와 끝 음
    오른쪽 끝(기둥) 근처에 아래로 짧게(0.3~1.2칸) 내려온 가는 세로 획이 있고, 그 윗끝에서 안쪽으로 가로 획이
    0.8칸 넘게 이어지면 참."""
    h, w = ink.shape[:2]

    def hook(cx, inward):
        for c in range(int(cx - 0.7 * il - xa), int(cx + 0.7 * il - xa) + 1):
            if not (1 <= c < w - 1):
                continue
            col = ink[:, c]
            r = 0
            while r < h:
                if not col[r]:
                    r += 1
                    continue
                r0 = r
                while r < h and col[r]:
                    r += 1
                ln = r - r0
                if not (0.3 * il <= ln <= 1.2 * il) or r >= h - 1:
                    continue
                # 가는 획: 획 가운데 높이에서 가로 폭 0.3칸 이하
                mid = (r0 + r) // 2
                a = c
                while a > 0 and ink[mid, a - 1]:
                    a -= 1
                b = c
                while b < w - 1 and ink[mid, b + 1]:
                    b += 1
                if b - a + 1 > 0.3 * il:
                    continue
                # 윗끝에서 안쪽으로 이어지는 가로(조금 기운) 획
                reach, rr, cc = 0, r0, c
                while 0 <= cc + inward < w:
                    nxt = [q for q in (rr - 2, rr - 1, rr, rr + 1, rr + 2) if 0 <= q < h and ink[q, cc + inward]]
                    if not nxt:
                        break
                    rr = min(nxt, key=lambda q: abs(q - rr))
                    cc += inward
                    reach += 1
                if reach >= 0.8 * il:
                    return True
        return False

    left = run[0].src_bbox[0]
    right = run[-1].src_bbox[0] + run[-1].src_bbox[2]
    return hook(left, +1) and hook(right, -1)


def recover_triplets(score, gray, staff_groups):
    """[v5.00] Audiveris가 놓친 셋잇단 '3' 찾기(실사용: 몽금포타령 끝 마디 — 같은 가락의 4마디는 읽고 6마디는 놓침,
    괄호 왼쪽 꺾쇠를 작은 이음줄로 읽음). 박자가 '넘치는' 한 성부 마디에서 오선 위 띠에 글꼴 숫자 3과 닮은 잉크가
    있고, 그 아래 이웃한 음들(2~4개)을 셋잇단으로 묶으면 넘친 만큼(묶음 길이의 1/3) 정확히 줄어들 때만."""
    from . import brush
    from score import editing as ed
    good = ("ok", "anacrusis", "time_change")
    out = []
    H, W = gray.shape[:2]
    for m in score.measures:
        st = ed.validate(score).get(m.number)
        if not st or st[0] != "over":
            continue
        excess = st[1] - st[2]
        grp = (staff_groups or {}).get(m.system) or []
        for sn, ys in enumerate(grp, start=1):
            es = sorted((e for e in m.elements if e.staff_no == sn and not e.is_grace and e.src_bbox),
                        key=lambda e: e.src_bbox[0])
            if len(es) < 2 or len({e.voice_no for e in es}) != 1:
                continue
            il = (ys[4] - ys[0]) / 4.0
            xa, xb = int(es[0].src_bbox[0] - il), int(min(W, es[-1].src_bbox[0] + es[-1].src_bbox[2] + il))
            ya, yb = int(max(0, ys[0] - 4.5 * il)), int(ys[0] - 0.15 * il)
            if xb - xa < 2 * il or yb - ya < il:
                continue
            ink = (gray[ya:yb, xa:xb] < 140)
            # [v6.30] 이미 셋잇단으로 읽힌 음들 위의 '3'은 가린다 — 그 3이 가장 닮아 보여 놓친 셋잇단의 3을 가렸다
            # (성가 057번 13·18마디: 셋잇단 두 묶음 중 둘째만 읽힘, 첫째의 3은 코드 글자 'Am'과 겹침)
            ink = ink.copy()
            for e in es:
                if e.in_triplet:
                    c0 = int(max(0, e.src_bbox[0] - 0.7 * il - xa))
                    c1 = int(min(ink.shape[1], e.src_bbox[0] + e.src_bbox[2] + 0.7 * il - xa))
                    ink[:, c0:c1] = False
            hit = brush.find_tuplet3(ink, il)
            dx = xa + hit[1] if hit and hit[0] >= 0.6 else None
            best = None
            for i in range(len(es)):
                for j in range(i + 1, min(len(es), i + 4)):
                    run = es[i:j + 1]
                    if any(e.in_triplet for e in run):
                        continue
                    T = sum(e.quarter_length() for e in run)
                    if abs(T / 3.0 - excess) > 1e-6:
                        continue
                    x0, x1 = run[0].src_bbox[0] - 0.5 * il, run[-1].src_bbox[0] + run[-1].src_bbox[2] + 0.5 * il
                    if dx is not None and x0 <= dx <= x1:
                        d = abs((x0 + x1) / 2.0 - dx)
                    elif _tuplet_bracket_hooks(ink, xa, ya, run, il):
                        # [v6.72] 숫자 3이 코드 글자와 겹쳐 안 보여도 괄호 양 끝 꺾쇠가 묶음 양 끝에 있으면
                        # 셋잇단(성가 239번 13·14마디: 3이 'E♭' 글자에 겹침)
                        d = 0.5 * il
                    else:
                        continue
                    if best is None or d < best[0]:
                        best = (d, run)
            if best is None:
                continue
            for e in best[1]:
                e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
            if (ed.validate(score).get(m.number) or ("",))[0] in good:
                out.append(f"{m.number}마디: 읽히지 않은 셋잇단음표(3)를 찾아 넣었습니다")
                break
            for e in best[1]:
                e.in_triplet = False
    # [v6.73] 반쪽 셋잇단 채우기: Audiveris가 셋잇단 셋 중 둘만 셋잇단으로 읽은 경우(성가 057번 6마디 — 3이 코드 글자
    # 'F/C' 옆에 붙어 묶음 범위를 잘못 잡음). 넘치는 한 성부 마디에서 셋잇단 음 바로 옆의 같은 길이 음 하나를
    # 셋잇단에 넣어 마디가 정확히 맞으면 넣는다.
    for m in score.measures:
        st = ed.validate(score).get(m.number)
        if not st or st[0] != "over":
            continue
        es = sorted((e for e in m.elements if not e.is_grace and e.src_bbox), key=lambda e: e.src_bbox[0])
        if len({(e.staff_no, e.voice_no) for e in es}) != 1:
            continue
        fixed_ = False
        for i, e in enumerate(es):
            if fixed_ or e.in_triplet or e.kind != "note":
                continue
            nb = [es[j] for j in (i - 1, i + 1) if 0 <= j < len(es)]
            if not any(q.in_triplet and q.duration_base == e.duration_base and not q.dotted for q in nb) or e.dotted:
                continue
            tri = [q for q in es if q.in_triplet]
            if len(tri) % 3 == 0:
                continue                                  # 이미 온전한 묶음들
            e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
            if (ed.validate(score).get(m.number) or ("",))[0] in good:
                out.append(f"{m.number}마디: 셋잇단음표 묶음에서 빠진 음을 넣었습니다")
                fixed_ = True
                continue
            # 묶음 안의 한 음 길이도 틀리게 읽힌 경우(4분 → 8분: 꼬리가 코드 글자에 겹침) — 셋을 같은 길이로
            odd = [q for q in tri if q.duration_base != e.duration_base and q.kind == "note" and not q.dotted]
            if len(tri) == 2 and len(odd) == 1 and odd[0].duration_base * 2 == e.duration_base:
                old_b = odd[0].duration_base
                odd[0].duration_base = e.duration_base
                if (ed.validate(score).get(m.number) or ("",))[0] in good:
                    out.append(f"{m.number}마디: 셋잇단음표 묶음을 바로잡았습니다(세 음을 같은 길이로)")
                    fixed_ = True
                    continue
                odd[0].duration_base = old_b
            e.in_triplet = False
    return out


def fix_slurs_from_omr(score, omr_path, staff_groups, sheet=1):
    """[v5.00] ① 셋잇단 괄호 꺾쇠 같은 작은 조각을 이음줄로 읽은 것 지우기 — 이음줄의 원본 곡선과 같은 자리의
    Audiveris 이음줄이 폭 1.3칸 미만·신뢰도 0.5 미만이면(이웃에 다른 이음줄이 있어도) 지운다.
    ② Audiveris가 찾고도 음에 잇지 않은 이음줄 넣기(몽금포타령 4·6마디: 붙임줄 G–G를 감싸는 G–F 이음줄,
    SLUR_BELOW 0.47·0.52) — 폭 3칸 이상·신뢰도 0.45 이상이고, 어느 이음줄의 곡선과도 겹치지 않으며, 양 끝
    1.2칸 안에 같은 보표의 서로 다른 음이 있을 때. 반환: 알림 문구 목록."""
    from score.model import Arc
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet)
    except Exception:
        return []
    inters = []
    for el in root.iter("slur"):
        b = el.find("bounds")
        if b is None:
            continue
        inters.append((float(b.get("x")), float(b.get("y")), float(b.get("w")), float(b.get("h")),
                       float(el.get("grade") or 0), el.get("shape") or ""))
    if not inters:
        return []
    ils = [(g[4] - g[0]) / 4.0 for gs in (staff_groups or {}).values() for g in gs]
    il0 = sorted(ils)[len(ils) // 2] if ils else 20.0

    def cbox(a):
        c = getattr(a, "src_curve", None)
        if not c:
            return None
        xs, ys_ = c[0::2], c[1::2]
        return min(xs), min(ys_), max(xs), max(ys_)
    n_drop = n_add = 0
    for a in list(score.arcs):
        bb = cbox(a)
        if a.kind != "slur" or bb is None or getattr(a, "auto_added", False):
            continue
        for x, y, w, h, g, _sh in inters:
            if abs(x - bb[0]) <= 6 and abs((x + w) - bb[2]) <= 6 and abs(y - bb[1]) <= 8:
                if w < 1.3 * il0 and g < 0.5:
                    score.arcs.remove(a)
                    a.start.slur_start = False
                    a.stop.slur_stop = False
                    n_drop += 1
                break
    boxes = [b for b in (cbox(a) for a in score.arcs) if b]
    notes_by = {}
    for m in score.measures:
        for e in m.elements:
            if e.kind == "note" and e.src_bbox and not e.is_grace:
                notes_by.setdefault((m.system, e.staff_no), []).append(e)
    for x, y, w, h, g, sh in inters:
        if w < 3 * il0 or g < 0.45:
            continue
        if any(min(x + w, b[2]) - max(x, b[0]) > 0.6 * min(w, b[2] - b[0]) and abs((y + h / 2.0) - (b[1] + b[3]) / 2.0) < 1.5 * il0
               and 0.6 * w < (b[2] - b[0]) < 1.6 * w for b in boxes):   # [v9.01] 훨씬 긴 호(감싸는 이음줄)는 다른 호
            continue
        best = None
        for (sid, sn), ns in notes_by.items():
            grp = (staff_groups or {}).get(sid) or []
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            if not (ys[0] - 4 * il <= y + h / 2.0 <= ys[4] + 4 * il):
                continue
            def near(px):
                c = [e for e in ns if abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - px) <= 1.2 * il]
                return min(c, key=lambda e: abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - px)) if c else None
            s_, e_ = near(x), near(x + w)
            if s_ is not None and e_ is not None and s_ is not e_:
                best = (s_, e_)
                break
        if best is None:
            continue
        s_, e_ = best
        if any({id(a.start), id(a.stop)} == {id(s_), id(e_)} for a in score.arcs):
            continue
        above = "ABOVE" in sh
        arc = Arc(start=s_, stop=e_, kind="slur", above=above)
        yb = (y + h) if not above else y
        y0 = y if not above else (y + h)
        arc.src_curve = (x, y0, x + 0.3 * w, yb + (h * 0.2 if not above else -h * 0.2),
                         x + 0.7 * w, yb + (h * 0.2 if not above else -h * 0.2), x + w, y0)
        score.arcs.append(arc)
        s_.slur_start, e_.slur_stop = True, True
        boxes.append((x, y, x + w, y + h))
        n_add += 1
    out = []
    if n_drop:
        out.append(f"작은 조각(잇단음표 괄호 등)을 이음줄로 잘못 읽은 {n_drop}곳을 지웠습니다")
    if n_add:
        out.append(f"Audiveris가 찾고도 잇지 않은 이음줄 {n_add}개를 넣었습니다")
    return out


def fix_under_dots(score, gray, staff_groups, text_items=()):
    """[v6.15] 박자가 '모자란' 마디에서 Audiveris의 셈점 놓침과 그 곁가지 실수를 함께 고친다(성가 023·231·336·466).
      ① 화음 머리 중 오선 밖·코드 글자 상자 안에 있는 것 지우기(기둥 끝 'Bb'·늘임표 둘레를 머리로 읽음)
      ② 원본에 숫자 3이 없는 잇단음표 표시 풀기(Audiveris가 마디 길이를 맞추려 스스로 붙인 셋잇단)
      ③ 다른 성부에 똑같이 겹친 음표 지우기(같은 머리·같은 길이 — 그 성부가 그것뿐일 때)
      ④ 머리 오른쪽(위 칸까지)에 점이 보이는 음표에 한꺼번에 점 붙이기 — 넘치면 꼬리가 둘인 8분음표를 16분으로
    모두 '그 마디가 정확히 맞을 때만' 받아들인다. 점은 하나씩이 아니라 보이는 것을 함께 붙인다
    (336번 21마디: 점이 둘인데 하나만 붙여도 우연히 박자가 맞는 오답이 생긴다). 반환: 알림 문구."""
    from score import editing as ed
    from . import brush
    good = ("ok", "anacrusis", "time_change")
    H, W = gray.shape[:2]
    out = []
    boxes = []
    for it in text_items or []:
        try:
            boxes.append((float(it["x0"]), float(it["y"]) - float(it["h"]) / 2.0,
                          float(it["x1"]), float(it["y"]) + float(it["h"]) / 2.0))
        except Exception:
            continue

    def il_of(m, sn):
        grp = (staff_groups or {}).get(m.system) or []
        if sn - 1 < len(grp):
            ys = grp[sn - 1]
            return (ys[4] - ys[0]) / 4.0, ys
        return None, None

    def dot_count(e, il):
        x0, y0, w, h = e.src_bbox
        cy = y0 + h / 2.0
        xa, xb = int(x0 + w + 0.1 * il), int(min(W, x0 + w + 1.6 * il))
        ya, yb = int(max(0, cy - 1.0 * il)), int(min(H, cy + 0.45 * il))
        if xb - xa < 3 or yb - ya < 3:
            return 0
        reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
        n, _l, st, _c = _ccs(reg, 8)
        return sum(1 for j in range(1, n)
                   if 0.15 * il <= st[j][2] <= 0.6 * il and 0.15 * il <= st[j][3] <= 0.6 * il
                   and abs(st[j][2] - st[j][3]) <= 0.3 * il
                   and st[j][0] > 0 and st[j][1] > 0
                   and st[j][0] + st[j][2] < reg.shape[1] and st[j][1] + st[j][3] < reg.shape[0])

    def ok(m):
        return (ed.validate(score).get(m.number) or ("",))[0] in good

    for m in score.measures:
        st = ed.validate(score).get(m.number)
        if not st or st[0] != "under":
            continue
        saved = list(m.elements)
        state = [(e, e.dotted, e.duration_base, e.in_triplet, getattr(e, "chord_group", -1)) for e in m.elements]
        what = []
        # ① 코드 글자 속 가짜 화음 머리
        for e in list(m.elements):
            cg = getattr(e, "chord_group", -1)
            if e.kind != "note" or cg in (-1, None) or not e.src_bbox:
                continue
            sibs = [x for x in m.elements if x is not e and getattr(x, "chord_group", -2) == cg and x.kind == "note"]
            il, ys = il_of(m, e.staff_no)
            if not sibs or not il:
                continue
            cx, cy = e.src_bbox[0] + e.src_bbox[2] / 2.0, e.src_bbox[1] + e.src_bbox[3] / 2.0
            outside = cy < ys[0] - 0.6 * il or cy > ys[4] + 0.6 * il
            if outside and any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes):
                m.elements.remove(e)
                if len(sibs) == 1:
                    sibs[0].chord_group = -1
                what.append("코드 글자를 머리로 읽은 것 지움")
        # ② 숫자 3이 없는 잇단음표
        trip = [e for e in m.elements if e.in_triplet and e.src_bbox]
        if trip:
            il, ys = il_of(m, trip[0].staff_no)
            if il:
                xa = int(max(0, min(e.src_bbox[0] for e in trip) - il))
                xb = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in trip) + il))
                found = False
                for ya, yb in ((ys[0] - 4.5 * il, ys[0] - 0.15 * il), (ys[4] + 0.15 * il, ys[4] + 4.5 * il)):
                    ya, yb = int(max(0, ya)), int(min(H, yb))
                    if yb - ya >= il and xb - xa >= 2 * il:
                        hit = brush.find_tuplet3(gray[ya:yb, xa:xb] < 140, il)
                        if hit and hit[0] >= 0.6:
                            found = True
                            break
                if not found:
                    for e in trip:
                        e.in_triplet = False
                    what.append("원본에 없는 셋잇단 표시 풂")
        # ③ 다른 성부에 겹친 같은 음표
        by_v = {}
        for e in m.elements:
            if not e.is_grace:
                by_v.setdefault((e.staff_no, e.voice_no), []).append(e)
        for (sn, v), es in list(by_v.items()):
            if v == 1 or not es:
                continue
            others = [x for (sn2, v2), xs in by_v.items() if sn2 == sn and v2 != v for x in xs]
            if all(e.kind == "note" and e.src_bbox and any(
                    o.kind == "note" and o.src_bbox and abs(o.src_bbox[0] - e.src_bbox[0]) < 2
                    and abs(o.src_bbox[1] - e.src_bbox[1]) < 2 and o.duration_base == e.duration_base
                    and o.step == e.step and o.octave == e.octave for o in others) for e in es):
                for e in es:
                    m.elements.remove(e)
                what.append("두 성부에 겹친 같은 음표 하나로")
        # ④ 점 붙이기(보이는 것 모두)
        cands = []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or not e.src_bbox or e.dotted:
                continue
            il, _ys = il_of(m, e.staff_no)
            if il and _dot_count_up(gray, e, il) == 1:
                cands.append(e)
        groups = []
        for e in cands:
            cg = getattr(e, "chord_group", -1)
            grp = [x for x in m.elements if x is e or (cg not in (-1, None) and getattr(x, "chord_group", -2) == cg)]
            if not any(e in g for g in groups):
                groups.append(grp)
        for g in groups:
            for x in g:
                x.dotted = True
        if groups:
            what.append(f"점 {len(groups)}개 붙임(원본에 점이 있음)")
        if not ok(m) and groups and (ed.validate(score).get(m.number) or ("",))[0] == "over":
            for e in m.elements:
                if e.kind == "note" and e.duration_base == 8 and not e.dotted and getattr(e, "beam_group", -1) == -1:
                    il, _ys = il_of(m, e.staff_no)
                    if il and _flag_strokes(gray, e, il) == 2:
                        e.duration_base = 16
                        what.append("꼬리 둘인 음 16분으로")
        if ok(m) and any(w.startswith("점") for w in what):
            out.append(f"{m.number}마디: " + ", ".join(dict.fromkeys(what)))
            continue
        # 되돌리기
        m.elements[:] = saved
        for e, d, b, t, cg in state:
            e.dotted, e.duration_base, e.in_triplet = d, b, t
            e.chord_group = cg
    return out


def fix_unbeamed_quarters(score, gray, staff_groups):
    """[v8.10] Audiveris가 빔을 못 찾아(.omr에 BEAM 없음) 4분음표로 읽은 음을 원본 잉크로 고친다.
    기둥 끝에 굵은 띠(빔)가 0.25~1.0칸 이어지고, 그 띠가 이웃 음의 기둥 쪽으로 향하면(또는 짧은 갈고리 빔) 빔 줄 수만큼
    8·16·32분으로 바꾼다(오 내 사랑 5·9~11마디: 점8분+16분, 8분 셋 묶음을 4분으로 읽어 음이 빠짐).
    화음은 함께 바꾸고, 꾸밈음·빈 머리·이미 꼬리/빔이 있는 음은 건드리지 않는다. 바뀐 마디는 뒤의 되살리기 단계가 채운다."""
    changed = []
    if gray is None:
        return []
    for m in sorted(score.measures, key=lambda q: q.number):
        grp = (staff_groups or {}).get(m.system) or []
        hit = False
        done_cg = set()
        for e in m.elements:
            if e.kind != "note" or e.is_grace or e.duration_base != 4 or not e.src_bbox \
                    or not getattr(e, "src_stem", None) or e.staff_no - 1 >= len(grp):
                continue
            cg = getattr(e, "chord_group", -1)
            if cg not in (-1, None) and cg in done_cg:
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            sx, sy0, sy1 = e.src_stem
            if sy1 - sy0 < 2.0 * il:
                continue
            nb = _beam_at_stem(gray, e, il) or 0
            if nb < 1:
                continue
            # 띠 따라가기: 기둥 끝에서 옆으로 굵은 잉크 띠를 따라가 1.2칸 이상 이어지고, 그 끝에 다른 기둥(머리 쪽으로
            # 1.5칸 이상 내려가는 세로 잉크)이 있으면 빔이다. 이음줄(가늘다)·글자(끝에 기둥 없음)는 걸러진다.
            up = (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (sy0 + sy1) / 2.0
            ty = sy0 if up else sy1
            ok = _beam_reaches_stem(gray, sx, ty, up, il)
            if ok is None:
                continue
            # 빔 구간 안에 다른 성부 음이 끼어 있으면(두 성부가 엇갈린 빔) 어느 성부의 빔인지 몰라 건드리지 않는다
            lo_, hi_ = min(sx, ok) - 0.3 * il, max(sx, ok) + 0.3 * il
            if any(q.kind == "note" and q.staff_no == e.staff_no and q.voice_no != e.voice_no and q.src_bbox
                   and lo_ <= q.src_bbox[0] + q.src_bbox[2] / 2.0 <= hi_ for q in m.elements):
                continue
            # (줄 수는 기둥 끝 바깥 1칸까지 이어진 띠로만 센다 — 바로 옆만 보면 빔에 붙은 코드 글자 획도 줄로 셌다)
            base = min(64, 4 * (2 ** int(nb)))
            grp_e = [q for q in m.elements if cg not in (-1, None) and getattr(q, "chord_group", -1) == cg
                     and q.src_bbox and abs(q.src_bbox[0] - e.src_bbox[0]) < 0.8 * il] or [e]
            # 빔 건너편 끝 기둥의 음도 함께(한쪽만 고치면 박자가 우연히 맞아 빠진 음이 숨는다 — 코드 글자가 빔에 붙은 마디)
            partners = [q for q in m.elements if q.kind == "note" and not q.is_grace and getattr(q, "src_stem", None)
                        and q.staff_no == e.staff_no and abs(q.src_stem[0] - ok) <= 0.5 * il
                        and not any(q is r for r in grp_e)]
            for q in partners:
                if q.duration_base == 4:
                    qn = max(1, _beam_at_stem(gray, q, il) or 0)
                    q.duration_base = min(64, 4 * (2 ** int(qn)))
                    q.ink_beam_fixed = True
            for q in grp_e:
                q.duration_base = base
                q.ink_beam_fixed = True
            # 빔 묶음 번호: 이미 묶인 쪽 번호를 이어 쓰고, 없으면 새 번호(셋잇단 등 뒤 단계가 꼬리로 그리지 않게)
            bgs = [q.beam_group for q in grp_e + partners if q.beam_group not in (-1, None)]
            if bgs:
                bg = bgs[0]
            else:
                bg = max([q.beam_group for mm in score.measures for q in mm.elements
                          if q.beam_group is not None] + [0]) + 1
            for q in grp_e + partners:
                if q.beam_group in (-1, None):
                    q.beam_group = bg
            if cg not in (-1, None):
                done_cg.add(cg)
            hit = True
        if hit:
            changed.append(m.number)
    return ["빔을 놓쳐 4분음표로 읽은 음의 길이를 원본 빔 줄 수로 고쳤습니다: "
            + ", ".join(f"{n}마디" for n in changed)] if changed else []


def _beam_reaches_stem(gray, sx, ty, up, il):
    """[v8.10] (sx, ty) 기둥 끝에서 왼쪽·오른쪽으로 굵은 띠(빔)를 따라가 다른 기둥에 닿는지 — 닿으면 그 기둥 x, 아니면 None."""
    H, W = gray.shape[:2]
    for side in (-1, 1):
        y = ty + (0.25 * il if up else -0.25 * il)
        x = int(sx + side * 0.3 * il)
        last = None
        miss = 0
        while 0 < x < W - 1 and abs(x - sx) < 12 * il:
            y0_, y1_ = int(max(0, y - 0.7 * il)), int(min(H, y + 0.7 * il))
            col = gray[y0_:y1_, x] < 140
            # 굵은 토막(빔 한 줄 ≈ 0.4~0.6칸)만 — 이음줄은 0.2칸 남짓이라 걸리지 않는다. 기준 y에 가장 가까운 토막을 따른다.
            runs, n0 = [], None
            for i, v in enumerate(list(col) + [False]):
                if v and n0 is None:
                    n0 = i
                elif not v and n0 is not None:
                    if i - n0 >= 0.3 * il:
                        runs.append((n0, i))
                    n0 = None
            if runs:
                r0, r1 = min(runs, key=lambda r: abs(y0_ + (r[0] + r[1]) / 2.0 - y))
                y = y0_ + (r0 + r1) / 2.0
                last = (x, y)
                miss = 0
            else:
                miss += 1
                if miss > 2:
                    break
            x += side
        if last is None or abs(last[0] - sx) < 1.2 * il:
            continue
        ex, ey = last
        # 끝 기둥: 띠 끝 근처 열에서 머리 쪽으로 1.5칸 이상 이어지는 세로 잉크
        for cx in range(int(ex) - 2 * side, int(ex) + side, side or 1):
            if not (1 <= cx < W - 1):
                continue
            yy = int(ey + (0.4 * il if up else -0.4 * il))
            n = 0
            while 0 <= yy < H and (gray[yy, cx - 1:cx + 2] < 140).any():
                yy += 1 if up else -1
                n += 1
            if n >= 1.5 * il:
                return float(cx)              # 끝 기둥의 x(참으로 쓰인다)
    return None


def split_far_chord_groups(score, staff_groups):
    """[v8.10] 같은 화음 번호인데 가로로 멀리(1.8칸 넘게 — 2도 화음의 비낀 머리보다 멀리) 떨어진 음은 화음이 아니다 — 번호를 x 묶음별로 다시 매긴다.
    (오 내 사랑 10마디: 첫 8분 F와 악센트 4분 G가 같은 번호라 G가 박자 합에서 빠졌다.) 혼자 남은 음은 -1."""
    n = 0
    top = max([q.chord_group for mm in score.measures for q in mm.elements if q.chord_group is not None] + [0]) + 1
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        by = {}
        orphans = []
        for e in m.elements:
            if e.kind == "note" and e.chord_group not in (-1, None) and e.src_bbox:
                by.setdefault(e.chord_group, []).append(e)
        for cg, mem in by.items():
            if len(mem) < 2:
                continue
            sn = mem[0].staff_no
            il = ((grp[sn - 1][4] - grp[sn - 1][0]) / 4.0) if sn - 1 < len(grp) else 20.0
            mem.sort(key=lambda e: e.src_bbox[0])
            clusters = [[mem[0]]]

            def dia_(q):
                return (_STEP.index(q.step) + 7 * (q.octave or 0)) if q.step in _STEP else None
            for e in mem[1:]:
                dx = e.src_bbox[0] - clusters[-1][-1].src_bbox[0]
                # 2도 화음은 머리가 옆으로 비껴 있다(1.8칸까지). [v8.22] 2도가 없는 화음에서 1.2칸 넘게 비껴 있으면 화음이 아니다
                # (노래로 배우는 음악사 118마디: 셋잇단 A3·D4를 한 화음으로 묶어 셋잇단이 통째로 사라짐)
                second = any(dia_(a) is not None and dia_(b) is not None and abs(dia_(a) - dia_(b)) == 1
                             for a in mem for b in mem)
                # (머리 폭이 작은 음 — 임시표 등을 Audiveris가 음으로 잘못 읽은 것 — 은 이 규칙으로 떼지 않는다)
                wmax = max(q.src_bbox[2] for q in mem)
                full = e.src_bbox[2] >= 0.85 * wmax and clusters[-1][-1].src_bbox[2] >= 0.85 * wmax
                if dx > 1.8 * il or (dx > 1.2 * il and not second and full):
                    clusters.append([e])
                else:
                    clusters[-1].append(e)
            if len(clusters) < 2:
                continue
            n += 1
            for i, cl in enumerate(clusters):
                for e in cl:
                    e.src_x = int(min(q.src_bbox[0] for q in cl))
                if len(cl) == 1:
                    cl[0].chord_group = -1
                    orphans.append((cl[0], il))
                elif i > 0:
                    for e in cl:
                        e.chord_group = top
                    top += 1
        # [v8.23] 떼어 낸 음이 바로 그 자리(0.5칸 안)의 같은 성부·같은 길이 음과 화음이면 그 화음으로 다시 붙인다
        # (하얀 겨울로 간다 35마디: Audiveris가 옥타브 화음 머리를 옆 화음 번호로 뒤섞어, 떼기만 하면 셋잇단 박이 넘쳤다)
        for e, il in orphans:
            if e.chord_group not in (-1, None):
                continue
            ex = e.src_bbox[0] + e.src_bbox[2] / 2.0
            best = None
            for q in m.elements:
                if q is e or q.kind != "note" or not q.src_bbox or q.is_grace != e.is_grace:
                    continue
                if q.staff_no != e.staff_no or q.voice_no != e.voice_no or q.duration_base != e.duration_base:
                    continue
                d = abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - ex)
                if d <= 0.5 * il and (best is None or d < best[0]):
                    best = (d, q)
            if best is None:
                continue
            q = best[1]
            if q.chord_group in (-1, None):
                q.chord_group = top
                top += 1
            e.chord_group = q.chord_group
            e.in_triplet = q.in_triplet
            e.src_x = q.src_x = int(min(e.src_bbox[0], q.src_bbox[0]))
    return n


def _ink_stem_probe(gray, box, il, sn=1):
    """[v8.10] 머리 상자(x, y, w, h)의 기둥을 원본 잉크에서 찾아 src_stem을 단 임시 음표를 돌려준다(없으면 None).
    길이 판정(_beam_at_stem·_flag_strokes)에 쓴다."""
    from score.model import Element
    x0, y0, w, h = box
    x1, y1 = x0 + w, y0 + h
    stem = _stem_dir(gray, (x0, y0, x1, y1), il)
    if stem is None:
        return None
    H, W = gray.shape[:2]
    best = None
    cols = range(int(x1) - 5, int(x1) + 3) if stem == "up" else range(int(x0) - 3, int(x0) + 6)
    for c in cols:
        if not (0 <= c < W):
            continue
        y = int(y0) if stem == "up" else int(y1)
        dy_ = -1 if stem == "up" else 1
        n = 0
        while 0 <= y < H and (gray[y, max(0, c - 1):c + 2] < 140).any():
            y += dy_
            n += 1
        if best is None or n > best[1]:
            best = (c, n, y)
    if best is None or best[1] < 1.8 * il:
        return None
    sx, _n, tip = best
    cy = (y0 + y1) / 2.0
    probe = Element(kind="note", duration_base=4, dotted=False, src_bbox=(x0, y0, w, h), src_x=x0, staff_no=sn)
    probe.src_stem = (float(sx), float(min(tip, cy)), float(max(tip, cy)))
    probe.stem_dir_img = stem
    return probe


def _beam_lines_near(gray, sx, ty, up, il):
    """[v8.10] 기둥 끝(sx, ty) 바로 옆(0.3~0.6칸) 세로줄에서 굵은 띠(빔·갈고리 빔) 줄 수를 센다(양쪽 중 큰 값).
    짧은 갈고리 빔(0.6칸 남짓)도 잡는다 — 점8분+16분의 16분 쪽."""
    H, W = gray.shape[:2]
    ya, yb = (int(ty - 0.3 * il), int(ty + 2.2 * il)) if up else (int(ty - 2.2 * il), int(ty + 0.3 * il))
    ya, yb = max(0, ya), min(H, yb)
    best = 0
    for side in (-1, 1):
        for f in (0.3, 0.45, 0.6):
            x = int(round(sx + side * f * il))
            if not (1 <= x < W - 1):
                continue
            col = (gray[ya:yb, x - 1:x + 2] < 140).all(axis=1)
            runs, n0 = 0, None
            for i, v in enumerate(list(col) + [False]):
                if v and n0 is None:
                    n0 = i
                elif not v and n0 is not None:
                    if 0.28 * il <= i - n0 <= 0.9 * il:
                        runs += 1
                    n0 = None
            # 띠는 기둥 끝에서 시작해 차례로 붙어 있어야 한다 — 3줄 넘으면 다른 것(글자 등)
            if runs <= 3:
                best = max(best, runs)
    return best


def snap_rest_boxes(score, gray, staff_groups):
    """[v8.10] 온·2분쉼표(네모 쉼표)의 원본 상자를 잉크에 맞춘다. Audiveris가 넘긴 높이가 실제 그림과 한 칸 넘게
    어긋난 경우가 있어(오 내 사랑 10마디 아래 성부 온쉼표: .omr 1472 ↔ 원본 1497) 그리면 엉뚱한 높이에 놓였다.
    같은 가로 자리에서 위아래 2.5칸 안의 꽉 찬 네모(높이 0.35~0.75칸, 폭의 80% 이상 검정)를 찾아 가장 가까운 것으로."""
    n = 0
    if gray is None:
        return 0
    H, W = gray.shape[:2]
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "rest" or e.duration_base not in (1, 2) or not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            x, y, w, h = e.src_bbox
            x0, x1 = int(x + 0.15 * w), int(x + 0.85 * w)
            if x1 - x0 < 3 or x0 < 0 or x1 > W:
                continue
            cy = y + h / 2.0
            ya, yb = max(0, int(cy - 2.5 * il)), min(H, int(cy + 2.5 * il))
            rows = (gray[ya:yb, x0:x1] < 140).mean(axis=1) >= 0.8
            # 오선 줄(가는 줄)도 꽉 찬 줄이라 섞이지만 높이 조건으로 거른다
            runs, n0 = [], None
            for i, v in enumerate(list(rows) + [False]):
                if v and n0 is None:
                    n0 = i
                elif not v and n0 is not None:
                    if 0.35 * il <= i - n0 <= 0.75 * il:
                        runs.append((ya + n0, ya + i))
                    n0 = None
            if not runs:
                continue
            r0, r1 = min(runs, key=lambda r: abs((r[0] + r[1]) / 2.0 - cy))
            if abs((r0 + r1) / 2.0 - cy) > 0.3 * il:
                e.src_bbox = (x, int(r0), w, int(r1 - r0))
                n += 1
    return n


def swap_rest_for_hidden_note(score, blobs, gray, staff_groups):
    """[v8.10] 한 성부 마디에서 쉼표 바로 위(또는 아래, 같은 박 자리)에 인식 안 된 음표 머리(+기둥)가 있고, 그 음의 길이가
    쉼표 길이와 같으면 — 그 자리의 위 성부 음을 Audiveris가 놓치고 아래 성부 쉼표를 대신 넣은 것이다
    (오 내 사랑 6마디: B♭ 2분음표가 .omr에 없고 그 밑의 2분쉼표가 박자를 채움). 음을 넣고 쉼표는 새 성부로 옮긴다.
    머리는 원본 잉크(빈 머리+기둥=2분, 검은 머리+기둥=4분+꼬리·빔 수)로 판정한다."""
    from score.model import Element, _alter_map
    from score import editing as ed
    if gray is None or not blobs:
        return []
    done = []
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    for m in sorted(score.measures, key=lambda q: q.number):
        grp = (staff_groups or {}).get(m.system) or []
        cap = ed._capacity_of(score, m)
        if ed.measure_status(m, cap) != "ok":
            continue
        for r in [e for e in m.elements if e.kind == "rest" and e.src_bbox and e.staff_no - 1 < len(grp)]:
            sn = r.staff_no
            mine = [e for e in m.elements if e.staff_no == sn]
            if len({e.voice_no for e in mine}) != 1:
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            rx, ry = r.src_bbox[0] + r.src_bbox[2] / 2.0, r.src_bbox[1] + r.src_bbox[3] / 2.0
            # 후보: 인식 안 된 머리 덩어리 + 같은 곡에서 인식된 머리 그림(빈 머리·검은 머리)을 본보기로 쉼표 위아래를 훑기
            # (기울어진 굵은 빈 머리는 _is_head_ink의 테두리 기준을 못 넘는다 — 오 내 사랑 6마디)
            cands = list(blobs) + _template_heads(score, gray, staff_groups, m.system, sn, ys, il, rx, ry)
            for b in cands:
                if b.get("kind") != "head" or b.get("staff_no") != sn or b.get("line") not in (None, m.system):
                    continue
                x0, y0, x1, y1 = b["box"]
                hx, hy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                if not (bd_ok(m, hx) and abs(hx - rx) < 1.0 * il and abs(hy - ry) >= 1.2 * il):
                    continue
                if any(e.src_bbox and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - hx) < 0.6 * il
                       and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - hy) < 0.6 * il for e in mine if e is not r):
                    continue
                pr = _ink_stem_probe(gray, (x0, y0, x1 - x0, y1 - y0), il, sn)
                if pr is None:
                    continue
                if b.get("hollow"):
                    base = 2
                else:
                    nfl = max(_flag_strokes(gray, pr, il) or 0, _beam_at_stem(gray, pr, il) or 0)
                    base = min(64, 4 * (2 ** int(nfl)))
                if base != r.duration_base:
                    continue
                cl = staff_clefs.get(m.system) or []
                clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
                dia = _DIA_TOP.get(clef, 38) - int(round((hy - ys[0]) / (il / 2.0)))
                step, octave = _STEP[dia % 7], dia // 7
                el = Element(kind="note", duration_base=base, dotted=r.dotted, step=step, octave=octave,
                             alter=_alter_map(score.key_at(m.number)).get(step, 0),
                             src_bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)), src_x=int(x0), staff_no=sn,
                             voice_no=r.voice_no, synthetic=True)
                el.auto_added = True
                el.stem_dir_img = pr.stem_dir_img
                el.src_stem = pr.src_stem
                old_v = r.voice_no
                r.voice_no = max(e.voice_no for e in m.elements) + 1
                m.elements.append(el)
                if ed.measure_status(m, cap) == "ok":
                    m.elements.sort(key=lambda e: (e.src_x if e.src_x is not None else 0))
                    done.append(f"{m.number}마디")
                    b["kind"] = "used"
                    break
                m.elements.remove(el)
                r.voice_no = old_v
    return ["쉼표가 대신 채운 자리의 놓친 음을 넣고 쉼표는 다른 성부로 옮겼습니다: " + ", ".join(done)] if done else []


def bd_ok(m, x):
    bd = getattr(m, "_src_bounds", None)
    return bool(bd) and bd[0] < x < bd[1]


_TPL_CACHE = {}


def _template_heads(score, gray, staff_groups, system, sn, ys, il, rx, ry):
    """[v8.10] 같은 곡의 인식된 머리(빈 머리=2분·온, 검은 머리)를 본보기로 (rx 근처, 보표 위아래 2칸) 머리를 찾는다.
    쉼표 높이(ry ±1.2칸)는 뺀다. 정규화 상관 0.72 이상의 가장 좋은 자리 하나."""
    import cv2
    key = (id(score), id(gray))
    tpls = _TPL_CACHE.get(key)
    if tpls is None:
        tpls = []
        for kind, pred in (("hollow", lambda e: e.duration_base in (1, 2)), ("black", lambda e: e.duration_base >= 4)):
            got = 0
            for mm in score.measures:
                for e in mm.elements:
                    if got >= 4 or e.kind != "note" or e.is_grace or not e.src_bbox or getattr(e, "synthetic", False) \
                            or not pred(e) or e.src_bbox[2] < 10:
                        continue
                    x, y, w, h = (int(v) for v in e.src_bbox)
                    t = gray[max(0, y):y + h, max(0, x):x + w]
                    if t.size and t.shape[0] == h and t.shape[1] == w:
                        tpls.append((kind, t.copy()))
                        got += 1
        _TPL_CACHE.clear()
        _TPL_CACHE[key] = tpls
    if not tpls:
        return []
    H, W = gray.shape[:2]
    x0, x1 = int(max(0, rx - 1.4 * il)), int(min(W, rx + 1.4 * il))
    y0, y1 = int(max(0, ys[0] - 2.5 * il)), int(min(H, ys[4] + 2.5 * il))
    roi = gray[y0:y1, x0:x1]
    best = None
    scaled = []
    for kind, t0 in tpls:
        for f in (1.0, 0.9, 0.8):                # 작은 머리(아래 성부·작게 찍힌 음)도
            scaled.append((kind, t0 if f == 1.0 else cv2.resize(t0, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)))
    for kind, t in scaled:
        if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
            continue
        res = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
        for _ in range(3):
            _mn, mx, _ml, (px, py) = cv2.minMaxLoc(res)
            cy = y0 + py + t.shape[0] / 2.0
            if abs(cy - ry) >= 1.2 * il:
                break
            res[max(0, py - 3):py + 4, :] = -1
        else:
            continue
        if mx >= 0.72 and (best is None or mx > best[0]):
            best = (mx, kind, (x0 + px, y0 + py, x0 + px + t.shape[1], y0 + py + t.shape[0]))
    if best is None:
        return []
    return [{"kind": "head", "box": best[2], "hollow": best[1] == "hollow", "staff_no": sn, "line": None,
             "_tpl": round(best[0], 2)}]


def recover_grace_notes(score, blobs, gray, staff_groups):
    """[v8.10] 작은 머리(0.55~0.86칸)+기둥이 큰 음표 바로 왼쪽(3칸 안)에 있으면 꾸밈음(앞꾸밈음)이다.
    Audiveris는 작은 머리 스위치가 꺼져 있으면 꾸밈음을 아예 찾지 않는다(오 내 사랑 4·22·23·26마디: 빔으로 묶인
    16분 꾸밈음 둘). 이웃한 작은 머리를 한 묶음으로 보고, 빔·꼬리 줄 수로 길이(없으면 8분)를 정해 뒤 음의 성부에 넣는다.
    이미 모델에 있는 꾸밈음과 같은 자리는 건너뛰고, 같은 묶음의 기존 꾸밈음 길이도 맞춘다."""
    from score.model import Element, _alter_map
    if gray is None or not blobs:
        return []
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    done = []
    for m in sorted(score.measures, key=lambda q: q.number):
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd:
            continue
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            mains = [e for e in m.elements if e.staff_no == sn and e.kind == "note" and not e.is_grace and e.src_bbox]
            graces = [e for e in m.elements if e.staff_no == sn and e.is_grace and e.src_bbox]
            small = []
            for b in blobs:
                if b.get("kind") != "head" or b.get("staff_no") != sn:
                    continue
                x0, y0, x1, y1 = b["box"]
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                if not (bd[0] < cx < bd[1]) or not (ys[0] - 3 * il <= cy <= ys[4] + 3 * il):
                    continue
                if not (0.5 * il <= y1 - y0 < 0.86 * il) or b.get("hollow"):
                    continue
                if any(abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 0.5 * il
                       and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cy) < 0.5 * il for e in mains):
                    continue
                if any(abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 0.9 * il
                       and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cy) < 0.9 * il for e in graces):
                    continue                       # 이미 있는 꾸밈음(상자가 조금 비껴 있어도) 자리
                pr = _ink_stem_probe(gray, (x0, y0, x1 - x0, y1 - y0), il * 0.75, sn)
                if pr is None:
                    continue
                small.append((cx, cy, b, pr))
            if not small:
                continue
            small.sort(key=lambda t: t[0])
            groups_ = []
            for t in small:
                if groups_ and t[0] - groups_[-1][-1][0] < 1.6 * il:
                    groups_[-1].append(t)
                else:
                    groups_.append([t])
            for gq in groups_:
                gx1 = gq[-1][0]
                nxt = [e for e in mains if 0 < e.src_bbox[0] - gx1 < 3.0 * il]
                if not nxt:
                    continue
                main = min(nxt, key=lambda e: e.src_bbox[0])
                # 길이: 묶음 안 기둥 끝의 빔 줄 수(꾸밈음 빔은 가늘어 작은 칸 기준), 없으면 꼬리 수, 그것도 없으면 8분
                nb = 0
                for cx, cy, b, pr in gq:
                    up = pr.stem_dir_img == "up"
                    sx, s0, s1 = pr.src_stem
                    nb = max(nb, _beam_lines_near(gray, sx, s0 if up else s1, up, il * 0.75),
                             _flag_strokes(gray, pr, il * 0.75) or 0)
                base = min(64, 4 * (2 ** max(1, int(nb))))
                cl = staff_clefs.get(m.system) or []
                clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
                for cx, cy, b, pr in gq:
                    x0, y0, x1, y1 = b["box"]
                    dia = _DIA_TOP.get(clef, 38) - int(round((cy - ys[0]) / (il / 2.0)))
                    step, octave = _STEP[dia % 7], dia // 7
                    el = Element(kind="note", duration_base=base, dotted=False, step=step, octave=octave,
                                 alter=_alter_map(score.key_at(m.number)).get(step, 0),
                                 src_bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)), src_x=int(x0), staff_no=sn,
                                 voice_no=main.voice_no, synthetic=True, is_grace=True)
                    el.auto_added = True
                    el.stem_dir_img = pr.stem_dir_img
                    m.elements.append(el)
                    b["kind"] = "used"
                # 같은 자리의 기존 꾸밈음(Audiveris가 하나만 읽은 것)도 길이를 맞춘다
                for e in graces:
                    if gq[0][0] - 1.6 * il <= e.src_bbox[0] + e.src_bbox[2] / 2.0 <= gx1 + 1.6 * il:
                        e.duration_base = base
                m.elements.sort(key=lambda e: (e.src_x if e.src_x is not None else 0))
                done.append(f"{m.number}마디")
    return ["작은 머리로 된 꾸밈음을 넣었습니다: " + ", ".join(sorted(set(done), key=lambda t: int(t[:-2])))] if done else []


def drop_dynamics_in_words(score, text_items):
    """[v8.10] 셈여림 기호가 PDF 글자 층의 더 긴 낱말 속 글자였으면 지운다 — 'a tempo'의 'mp'를 mp로 읽음(오 내 사랑 18마디).
    같은 글자 항목에 그 셈여림이 낱말 그대로(pp, mf 등 따로 떨어진 토막) 있으면 진짜 기호로 보고 둔다."""
    import re
    words = []
    for it in text_items or []:
        t = (it.get("text") or "").strip()
        if not t or it.get("x0") is None:
            continue
        try:
            x0, x1, y, h = float(it["x0"]), float(it["x1"]), float(it["y"]), float(it.get("h") or 0)
        except (TypeError, ValueError, KeyError):
            continue
        if x1 > x0 and h > 0:
            words.append((x0, y - 0.3 * h, x1, y + 1.3 * h, t))
    if not words:
        return 0
    n = 0
    for m in score.measures:
        for e in m.elements:
            d = e.dynamic
            if not isinstance(d, dict) or not d.get("key") or d.get("x") is None or d.get("y") is None:
                continue
            k = str(d["key"])
            for x0, y0, x1, y1, t in words:
                if not (x0 <= d["x"] <= x1 and y0 <= d["y"] <= y1):
                    continue
                toks = re.findall(r"[A-Za-z]+", t)
                if k in toks:
                    break                          # 따로 적힌 진짜 셈여림
                if any(k in w_ and len(w_) > len(k) for w_ in toks):
                    e.dynamic = None
                    n += 1
                    break
    return n


def drop_dynamics_in_ink_words(score, gray, staff_groups):
    """[v8.10] 셈여림 기호가 원본에서 다른 글자와 붙어 한 낱말을 이루면(이탤릭 'a tempo'의 'mp' — PDF 글자 층이 없는
    악보, 오 내 사랑 18마디) 셈여림이 아니다. 기호 자리의 잉크 덩어리들을 모아 상자를 만들고, 같은 높이 줄에서
    글자 높이의 0.3배 안쪽으로 붙은 다른 글자 덩어리가 있으면 지운다. 띄어 쓴 'pp a tempo'의 pp는 남는다."""
    import cv2
    if gray is None:
        return 0
    H, W = gray.shape[:2]
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            d = e.dynamic
            if not isinstance(d, dict) or not d.get("key") or d.get("x") is None or d.get("y") is None:
                continue
            if e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            k = str(d["key"])
            cx, cy = float(d["x"]), float(d["y"])
            hw, hh = 0.55 * il * len(k), 0.7 * il
            x0, x1 = int(max(0, cx - hw - 3 * il)), int(min(W, cx + hw + 3 * il))
            y0, y1 = int(max(0, cy - 1.5 * il)), int(min(H, cy + 1.5 * il))
            roi = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
            if not roi.any():
                continue
            nl, lab, stats, cents = cv2.connectedComponentsWithStats(roi, 8)
            comps = []
            for i in range(1, nl):
                bx, by, bw, bh, area = stats[i]
                if area < 4 or bw > 3 * il or bh > 2.0 * il:
                    continue
                comps.append((x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh))
            mine = [c for c in comps if cx - hw <= (c[0] + c[2]) / 2.0 <= cx + hw and cy - hh <= (c[1] + c[3]) / 2.0 <= cy + hh]
            if not mine:
                continue
            ux0, ux1 = min(c[0] for c in mine), max(c[2] for c in mine)
            uy0, uy1 = min(c[1] for c in mine), max(c[3] for c in mine)
            th = max(1.0, uy1 - uy0)
            word = False
            for c in comps:
                if c in mine:
                    continue
                if min(uy1, c[3]) - max(uy0, c[1]) < 0.4 * min(th, c[3] - c[1]):
                    continue                        # 같은 높이 줄이 아님
                if not (0.3 * th <= c[3] - c[1] <= 1.6 * th):
                    continue                        # 글자 크기가 아님(오선·이음줄 조각)
                gap = max(ux0 - c[2], c[0] - ux1)
                if 0 <= gap < 0.3 * th:
                    word = True
                    break
            if word:
                e.dynamic = None
                n += 1
    return n


def normalize_side_rests(score, staff_groups):
    """[v8.10] 한 선율이 두 성부로 갈라져 읽힌 마디: 다른 음과 같은 박 자리(세로로 겹침)에 있는 쉼표만 '다른 성부'이고
    나머지가 겹침 없이 한 줄로 이어져 마디를 정확히 채우면, 나머지를 한 성부로 모으고 겹친 쉼표만 다른 성부로 둔다
    (오 내 사랑 11마디: 위 성부 8분 넷 뒤의 4분·8분 둘이 아래 2분쉼표의 성부로 읽힘 — 마디는 '맞음'이라 눈에 안 띔)."""
    from score import editing as ed
    done = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        cap = ed._capacity_of(score, m)
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace and e.src_bbox]
            if len({e.voice_no for e in mine}) < 2:
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            coll_r = [r for r in mine if r.kind == "rest" and any(
                q.kind == "note" and q.voice_no != r.voice_no and abs(q.src_bbox[0] - r.src_bbox[0]) < 0.8 * il
                for q in mine)]
            if not coll_r:
                continue
            line_e = [e for e in mine if not any(e is r for r in coll_r)]
            if len({e.voice_no for e in line_e}) < 2:
                continue
            slots = {}
            for e in line_e:
                slots.setdefault(e.chord_group if (e.kind == "note" and e.chord_group != -1) else id(e), e)
            lx = sorted(q.src_bbox[0] for q in slots.values())
            if any(b_ - a_ < 0.8 * il for a_, b_ in zip(lx, lx[1:])):
                continue
            if abs(sum(q.quarter_length() for q in slots.values()) - cap) > 1e-6:
                continue
            first = min((e for e in line_e if e.kind == "note"), key=lambda e: e.src_bbox[0], default=None)
            if first is None:
                continue
            v_main = first.voice_no
            v_side = next((r.voice_no for r in coll_r if r.voice_no != v_main), None) \
                or next(vv for vv in range(1, 9) if vv != v_main)
            saved = [(e, e.voice_no) for e in mine]
            for e in line_e:
                e.voice_no = v_main
            for r in coll_r:
                r.voice_no = v_side
            if ed.measure_status(m, cap) == "ok":
                done.append(m.number)
            else:
                for e, v in saved:
                    e.voice_no = v
    return ["두 성부로 갈라 읽은 한 선율을 모으고 겹친 쉼표만 다른 성부로 두었습니다: "
            + ", ".join(f"{n}마디" for n in sorted(set(done)))] if done else []


def _ink_outline(gray, x0, y0, x1, y1, mask):
    """[v9.71] 덩어리 mask(살짝 부풀린 것) 안의 원본 잉크 윤곽 [(점들, 구멍인지)] — 물결이 점점 작아지는 모양까지 그대로 그린다."""
    raw = ((gray[y0:y1, x0:x1] < 140) & mask).astype(np.uint8)
    cs, hier = cv2.findContours(raw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for k, c in enumerate(cs):
        if len(c) >= 6:
            out.append(([(float(p[0][0] + x0), float(p[0][1] + y0)) for p in c], bool(hier[0][k][3] >= 0)))
    return out


def recover_wavy_glissandos(score, gray, staff_groups):
    """[v8.10] 이웃한 두 음 사이의 물결선(오 내 사랑 18마디 B♭→E♭ 포르타멘토)을 물결 글리산도로 넣는다 — 제1원칙.
    잉크 덩어리 하나가 가로로 1.5칸 넘게 길고, 키는 0.3~1.4칸, 가운데 높이선이 위아래로 4번 넘게 오르내리며
    (물결), 앞 음 오른쪽과 뒤 음 왼쪽 사이에 있을 때. Audiveris는 이 기호를 모른다(.omr에 없음)."""
    import cv2
    if gray is None:
        return 0
    H, W = gray.shape[:2]
    n = 0
    have = getattr(score, "glissandos", None) or []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        nxt_m = next((q for q in score.measures if q.number == m.number + 1 and q.system == m.system), None)
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            notes_ = sorted([e for e in m.elements + (nxt_m.elements if nxt_m else [])
                             if e.staff_no == sn and e.kind == "note" and not e.is_grace and e.src_bbox],
                            key=lambda e: e.src_bbox[0])
            for a, b in zip(notes_, notes_[1:]):
                if a not in m.elements:
                    continue
                if any(g.get("start") is a for g in have):
                    continue
                xa = a.src_bbox[0] + a.src_bbox[2] + 0.2 * il
                xb = b.src_bbox[0] - 0.2 * il
                if xb - xa < 2.0 * il:
                    continue
                ya = a.src_bbox[1] + a.src_bbox[3] / 2.0
                yb = b.src_bbox[1] + b.src_bbox[3] / 2.0
                y0 = int(max(0, min(ya, yb) - 1.5 * il))
                y1 = int(min(H, max(ya, yb) + 1.5 * il))
                x0, x1 = int(max(0, xa)), int(min(W, xb))
                roi = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
                if roi.shape[1] < 3 * il:
                    continue
                # 오선 줄 지우기(길게 곧은 가로 잉크) 뒤 끊긴 곳을 살짝 이어 붙인다
                hor = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(2.5 * il), 1)))
                raw_ = roi & (1 - hor)
                roi = cv2.dilate(raw_, np.ones((3, max(3, int(0.3 * il)) | 1), np.uint8))      # [v10.02] 오선이 가른 물결을 옆으로 더 잇는다
                nl, lab, st, _c = cv2.connectedComponentsWithStats(roi, 8)
                for i in range(1, nl):
                    bx, by, bw, bh, area = st[i]
                    if bw < 2.0 * il or not (0.3 * il <= bh <= 4.0 * il):
                        continue
                    cols = [np.nonzero((lab[:, c] == i) & (raw_[:, c] > 0))[0] for c in range(bx, bx + bw)]
                    mids = [float(c_.mean()) for c_ in cols if c_.size]
                    if len(mids) < 10:
                        continue
                    # 오르내림 횟수(기울기 부호 바뀜) — 1칸에 1번 넘게
                    xs_ = np.arange(len(mids), dtype=float)
                    mids_d = np.array(mids) - np.polyval(np.polyfit(xs_, mids, 1), xs_)   # 비스듬한 물결도
                    if mids_d.max() - mids_d.min() > 1.8 * il:   # [v9.71] 점점 잦아드는 물결은 첫 물결이 크다(교과서 5e22f5aa)
                        continue                      # 물결이 아니라 크게 휜 곡선(이음줄)
                    # 오르내림: 앞 꼭짓점에서 0.2칸 넘게 되돌아설 때만 한 번(잡음·톱니는 세지 않음)
                    k_ = max(3, int(0.15 * il)) | 1
                    sm = np.convolve(mids_d, np.ones(k_) / k_, mode="valid")
                    hyst = (0.13 if bw >= 5 * il else 0.2) * il      # [v10.02] 낮고 긴 물결(오 내 사랑 22마디)
                    turns, dirn = 0, 0
                    lo_ = hi_ = float(sm[0]) if sm.size else 0.0
                    for v_ in sm:                             # [v10.02] 낮은 물결은 첫 값에서 재면 끝내 방향이 정해지지 않았다
                        v_ = float(v_)
                        lo_, hi_ = min(lo_, v_), max(hi_, v_)
                        if dirn <= 0 and v_ - lo_ > hyst:
                            turns, dirn, hi_ = turns + (dirn != 0), 1, v_
                        elif dirn >= 0 and hi_ - v_ > hyst:
                            turns, dirn, lo_ = turns + (dirn != 0), -1, v_
                    if turns < max(4, int(bw / il)):
                        continue
                    gx1, gx2 = x0 + bx, x0 + bx + bw
                    gy1 = y0 + mids[0]
                    gy2 = y0 + mids[-1]
                    if getattr(score, "glissandos", None) is None:
                        score.glissandos = []
                    score.glissandos.append({"start": a, "stop": b, "x1": float(gx1), "y1": float(gy1),
                                             "x2": float(gx2), "y2": float(gy2), "wavy": True,
                                             "shape": _ink_outline(gray, x0, y0, x1, y1, lab == i)})
                    n += 1
                    break
    return n


def recover_side_rests(score, omr_path, staff_groups, sheet=None):
    """[v8.10] (모든 되살리기가 끝난 뒤) 다른 성부의 쉼표를 넣는다."""
    from score.model import Element
    from score import editing as ed
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet or getattr(score, "_omr_sheet", 1))
    except Exception:
        return []
    rests, dots = [], []
    for el in root.iter():
        if el.tag not in ("rest", "augmentation-dot"):
            continue
        b = el.find("bounds")
        if b is None:
            continue
        try:
            box = tuple(float(b.get(k)) for k in ("x", "y", "w", "h"))
        except (TypeError, ValueError):
            continue
        if el.tag == "rest":
            base = _OMR_REST_BASE.get(el.get("shape") or "")
            if base and float(el.get("grade") or 0) >= 0.5:
                rests.append((box, base))
        else:
            dots.append(box)
    if not rests:
        return []
    last_no = max((q.number for q in score.measures), default=0)
    # [v8.10] 다른 성부의 쉼표: 음표 바로 위·아래(같은 박 자리)에 있는데 내보내지 않은 쉼표(Audiveris가 아래 성부를
    # 만들지 않음 — 오 내 사랑 10·28마디 아래 성부 온쉼표, 29마디 2분쉼표). 새 성부로 넣어 보고 마디가 그대로
    # '맞음'(생략 쉼표 관례 포함)이면 둔다. 제1원칙: 원본에 있는 기호는 그 자리에 그린다.
    done2 = []
    for m in sorted(score.measures, key=lambda q: q.number):
        if getattr(m, "free_meter", False):
            continue
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd or bd[1] > 1e8:
            continue
        cap = ed._capacity_of(score, m)
        st_before = ed.measure_status(m, cap)
        if st_before not in ("ok", "under"):
            continue
        # '부족'은 곡(장) 끝 못갖춘마디(부족한 채로 둘 수 있음)와, [v8.26] 넣어서 마디가 '맞음'이 되는 경우만
        # (목동의 노래 16마디: 아래 성부 첫 8분쉼표를 Audiveris가 읽고도 내보내지 않아 아래 성부 0.5박 부족)
        under_fix_only = st_before == "under" and m.number != last_no
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            mine = [e for e in m.elements if e.staff_no == sn and e.src_bbox]
            notes_ = [e for e in mine if e.kind == "note" and not e.is_grace]
            if not notes_:
                continue
            for (x, y, w, h), base in rests:
                cx, cy = x + w / 2.0, y + h / 2.0
                if not bd[0] < cx < bd[1]:
                    continue
                # 높이: 오선 위·아래 1.2칸 안, [v8.26] 또는 바로 위·아래 음 머리(오선 밖 덧줄 음)에서 1.5칸 안
                # (목동의 노래 16마디: 오선 아래 D4 밑의 8분쉼표 — 오선에서 2.3칸)
                near_col = [q for q in notes_ if abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - cx) < 1.6 * il]
                lo_y = min([ys[0]] + [q.src_bbox[1] for q in near_col]) - (1.5 if near_col else 1.2) * il
                hi_y = max([ys[4]] + [q.src_bbox[1] + q.src_bbox[3] for q in near_col]) + (1.5 if near_col else 1.2) * il
                if not (max(lo_y, ys[0] - 3.0 * il) <= cy <= min(hi_y, ys[4] + 3.0 * il)):
                    continue
                if w < 0.5 * il:
                    continue                   # 가는 세로 조각(마디선·기둥)을 쉼표로 읽은 것
                # 이미 있는 기호와 겹치면(내보낸 쉼표 자체 등) 넘어간다
                if any(abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 0.8 * il
                       and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cy) < 0.8 * il for e in mine):
                    continue
                col = [q for q in notes_ if abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - cx) < 1.6 * il]
                if not col:
                    continue
                # 음표와 세로로 떨어져 있어야(같은 높이면 같은 성부 자리)
                if min(abs(q.src_bbox[1] + q.src_bbox[3] / 2.0 - cy) for q in col) < 1.2 * il:
                    continue
                dotted = any(x + w <= dx <= x + w + 1.4 * il and y - 0.3 * il <= dy_ + dh / 2.0 <= y + h + 0.3 * il
                             for dx, dy_, dw, dh in dots)
                # 넣을 성부: 그 쉼표와 같은 쪽(위/아래)에 있는 기존 다른 성부가 먼저(아래 성부가 2분쉼표 뒤 음으로
                # 이어지는 마디 — 새 성부를 만들면 생략 쉼표 관례에 걸린다), 안 되면 새 성부
                coll_v = {q.voice_no for q in col}
                other_v = sorted({q.voice_no for q in mine if q.voice_no not in coll_v and q.staff_no == sn})
                v_try = other_v + [max(e.voice_no for e in m.elements) + 1]
                el = Element(kind="rest", duration_base=base, dotted=dotted, src_bbox=(int(x), int(y), int(w), int(h)),
                             src_x=int(x), staff_no=sn, voice_no=v_try[-1])
                el.auto_added = True
                sums_before = {k_: v_ for k_, v_ in m.quarter_sum_by_voice(cap).items()}
                m.elements.append(el)
                for v2 in v_try:
                    el.voice_no = v2
                    if ed.measure_status(m, cap) == "ok":
                        break
                st_after = ed.measure_status(m, cap)
                # 맞음이면 그대로, '부족'이던 마디(곡 끝 못갖춘마디 등)는 원래 성부 합이 그대로이고 새 성부가 넘치지 않을 때
                keep = st_after == "ok" or (st_before == "under" and not under_fix_only and st_after == "under"
                                            and m.quarter_sum_by_voice(cap).get((sn, v2), 0.0) <= cap + 1e-6
                                            and all(abs(m.quarter_sum_by_voice(cap).get(k_, 0.0) - v_) < 1e-6
                                                    for k_, v_ in sums_before.items()))
                if keep:
                    m.elements.sort(key=lambda e: (e.src_x if e.src_x is not None else 0))
                    mine.append(el)
                    done2.append(f"{m.number}마디")
                else:
                    m.elements.remove(el)
    return ["다른 성부의 쉼표(음표 위·아래)를 넣었습니다: " + ", ".join(done2)] if done2 else []


def fix_staff_key_disagreement(score, omr_path, staff_groups, sheet=None):
    """[v8.20] 한 줄(같은 시스템)의 보표들이 서로 다른 조표로 읽혔으면 하나로 맞춘다 — Audiveris가 조표 바로 뒤
    첫 음의 제자리표(♮)를 세 번째 플랫으로 읽어 그 보표만 ♭3개가 되고(신뢰도 0.60 — 다른 보표 0.73), 줄 전체가
    E♭장조로 바뀌어 A가 A♭으로 나왔다(첫눈 오는 날 만나자 35마디). 신뢰도가 가장 높은 보표의 조표를 쓰되,
    앞 조표와 같은 값이 후보에 있으면 그것을 먼저 본다. 바뀐 마디들의 음높이는 새 조표로 다시 매긴다(임시표 있는 음은 그대로).
    반환: 알림 문구 목록."""
    if not omr_path:
        return []
    try:
        root = _sheet_root(omr_path, sheet or getattr(score, "_omr_sheet", 1))
    except Exception:
        return []
    keys = []                                       # (가운데 y, fifths, grade)
    for el in root.iter("key"):
        b = el.find("bounds")
        if b is None or el.get("fifths") is None:
            continue
        try:
            keys.append((float(b.get("y")) + float(b.get("h")) / 2.0, int(el.get("fifths")), float(el.get("grade") or 0)))
        except (TypeError, ValueError):
            continue
    if not keys:
        return []
    from score.model import _alter_map
    ms = sorted(score.measures, key=lambda m: m.number)
    first_of = {}
    for m in ms:
        first_of.setdefault(m.system, m)
    done = []
    prev_key = score.fifths
    for line in sorted(first_of):
        grp = (staff_groups or {}).get(line) or []
        fm = first_of[line]
        cur = score.key_at(fm.number)
        per = []
        for ys in grp:
            il = (ys[4] - ys[0]) / 4.0
            ks = [(f, g) for cy, f, g in keys if ys[0] - 2.0 * il <= cy <= ys[4] + 2.0 * il]
            if ks:
                per.append(max(ks, key=lambda t: t[1]))
        if len(per) < 2 or len({f for f, _g in per}) < 2:
            prev_key = cur
            continue
        cand = {f for f, _g in per}
        best = prev_key if prev_key in cand else max(per, key=lambda t: t[1])[0]
        if best == cur:
            prev_key = cur
            continue
        # 이 줄 첫 마디부터 다음 조표 바뀜 전까지 새 조표로(앞 조표와 같으면 바뀜 표시는 없앤다)
        before = score.key_at(fm.number - 1) if fm is not ms[0] else None
        fm.key_change = None if (before is not None and best == before) else best
        if fm is ms[0]:
            score.fifths = best
            fm.key_change = None
        amap = _alter_map(best)
        for m in ms:
            if m.number < fm.number:
                continue
            if m.number > fm.number and m.key_change is not None:
                break
            carried = {}
            for e in sorted(m.elements, key=lambda q: q.src_x or 0):
                if e.kind != "note" or not e.step:
                    continue
                if e.accidental:
                    carried[(e.staff_no, e.step, e.octave)] = {"sharp": 1, "flat": -1, "natural": 0}.get(e.accidental, e.alter)
                    continue
                e.alter = carried.get((e.staff_no, e.step, e.octave), amap.get(e.step, 0))
        done.append(f"{fm.number}마디({cur}→{best})")
        prev_key = best
    return ["보표마다 다르게 읽힌 조표를 하나로 맞췄습니다(제자리표를 플랫으로 읽음 등): " + ", ".join(done)] if done else []


def tidy_hairpins(score, gray, staff_groups):
    """[v8.20] 쐐기(크레센도·디크레센도) 정리.
    ① 원본 자리가 없는 자동 쐐기(MusicXML에만 있고 .omr 모양을 못 짝지음)가 같은 음 구간의 같은 종류 쐐기와
       겹치면 지운다 — 기본 높이(보표 아래)에 한 번 더 그려졌다(하얀 겨울로 간다 17마디).
    ② 원본 좌표 쐐기의 두 끝을 원본 잉크를 따라 늘린다 — Audiveris 상자가 끝(뾰족한 쪽·벌어진 쪽)을 조금 덜 담아
       원본에만 남은 꼬리가 붉은 덩어리로 떴다(첫눈 오는 날 만나자·하얀 겨울로 간다 여러 곳). 반환 (지운 수, 늘린 수)."""
    hps = list(getattr(score, "hairpins", None) or [])
    if not hps:
        return 0, 0
    xs = {}
    for m in score.measures:
        for e in m.elements:
            if e.src_bbox:
                xs[id(e)] = (e.src_bbox[0], m.system)
    removed = 0
    keep = []
    for hp in hps:
        if hp.x1 is None and getattr(hp, "auto", False) and not getattr(hp, "text", None):
            a, b = xs.get(id(hp.start)), xs.get(id(hp.stop))
            if a and b:
                lo, hi = sorted((a[0], b[0]))
                dup = any(o is not hp and o.kind == hp.kind and o.x1 is not None and a[1] == b[1]
                          and min(hi, o.x2) - max(lo, o.x1) > -20 for o in hps
                          if xs.get(id(o.start), (0, None))[1] == a[1])
                if dup:
                    removed += 1
                    continue
        keep.append(hp)
    score.hairpins = keep
    extended = 0
    if gray is None:
        return removed, 0
    H, W = gray.shape[:2]
    ils = [(g[4] - g[0]) / 4.0 for gs in (staff_groups or {}).values() for g in gs]
    il = float(np.median(ils)) if ils else 20.0
    ink = gray < 140
    for hp in keep:
        if hp.x1 is None or hp.y is None or not hp.h:
            continue
        half = hp.h / 2.0
        narrow_left = hp.kind == "cresc"

        def has(x, y):
            x, y0, y1 = int(round(x)), int(round(y - 0.18 * il)), int(round(y + 0.18 * il))
            return 0 <= x < W and ink[max(0, y0):min(H, y1 + 1), x].any()
        slope = half / max(1.0, hp.x2 - hp.x1)          # 위 선이 가운데에서 벌어지는 기울기
        for side in (-1, 1):
            x = hp.x1 if side < 0 else hp.x2
            at_narrow = (side < 0) == narrow_left
            if not at_narrow:
                # 벌어진 쪽의 실제 벌어짐(상자 높이엔 선 두께·여유가 섞여 있다): 그 끝 열의 위·아래 잉크
                cx_ = int(round(x - side * 2))
                if 0 <= cx_ < W:
                    y_base = int(max(0, hp.y - half - 0.3 * il))
                    col_ = np.nonzero(ink[y_base:int(min(H, hp.y + half + 0.3 * il)), cx_])[0]
                    # 위·아래 선 토막(가운데 잉크) — 두 토막일 때만
                    runs_c = []
                    for v_ in col_:
                        if runs_c and v_ - runs_c[-1][1] <= 1:
                            runs_c[-1][1] = v_
                        else:
                            runs_c.append([v_, v_])
                    if len(runs_c) >= 2:
                        top_c = y_base + (runs_c[0][0] + runs_c[0][1]) / 2.0
                        bot_c = y_base + (runs_c[-1][0] + runs_c[-1][1]) / 2.0
                        if 0.3 * il <= bot_c - top_c <= 3.0 * il:
                            # 제1원칙: 벌어짐·높이를 원본 선 가운데에 맞춘다(Audiveris 상자 높이는 선 두께·여유가 섞여
                            # 위아래로 4~6px씩 더 벌어져 원본 선이 붉게 남았다)
                            half = (bot_c - top_c) / 2.0
                            hp.y = float((top_c + bot_c) / 2.0)
                            hp.h = float(bot_c - top_c)
                            slope = half / max(1.0, hp.x2 - hp.x1)
                            extended += 1
            miss, step, last = 0, 0, x
            while step < 4.0 * il:
                step += 1
                xx = x + side * step
                if at_narrow:
                    spread = max(0.0, half - slope * (step + (hp.x2 - hp.x1)))  # 뾰족한 쪽은 거의 한 점
                    ok = has(xx, hp.y - spread) or has(xx, hp.y + spread)
                else:
                    spread = half + slope * step
                    ok = has(xx, hp.y - spread) and has(xx, hp.y + spread)
                if ok:
                    last, miss = xx, 0
                else:
                    miss += 1
                    if miss > 2:
                        break
            if abs(last - x) >= 2:
                if side < 0:
                    hp.x1 = float(last)
                else:
                    hp.x2 = float(last)
                extended += 1
    return removed, extended


def _printed_accidental(gray, m, e, il):
    """[v8.20] 머리 바로 왼쪽에 찍힌 임시표 종류("sharp"/"flat"/"natural")와 닮은 정도, 없으면 (None, 0)."""
    from . import brush
    H, W = gray.shape[:2]
    x0, y0, w, h = e.src_bbox
    cy = y0 + h / 2.0
    xa, xb = int(max(0, x0 - 1.55 * il)), int(x0 - 0.08 * il)
    ya, yb = int(max(0, cy - 2.0 * il)), int(min(H, cy + 1.7 * il))
    if xb - xa < 0.8 * il or yb - ya < 2 * il:
        return None, 0.0
    near_ = [o for o in m.elements if o is not e and o.src_bbox and o.src_bbox[0] + o.src_bbox[2] > xa
             and o.src_bbox[0] < xb and abs((o.src_bbox[1] + o.src_bbox[3] / 2.0) - cy) < 3.5 * il]
    if near_:                                   # 앞 음의 머리·기둥 오른쪽부터만 본다
        xa = int(max(o.src_bbox[0] + o.src_bbox[2] for o in near_) + 0.12 * il)
        if xb - xa < 0.5 * il:
            return None, 0.0
    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.2 * il)), 1))
    wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, hk)
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(2, int(0.28 * il))))
    thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, vk)
    clean = reg & ~(wide & ~thick & 1)
    yy, xx = np.nonzero(clean)
    if len(xx) < 0.25 * il * il:
        return "none", 1.0                       # 머리 왼쪽이 비어 있다 — 찍힌 임시표 없음
    # 창을 가로지르는 빔·이음줄(창 양 끝에 닿는 덩어리)은 뺀다
    n_, lab_, st_, _c = _ccs(clean, 8)
    keep_ = np.zeros_like(clean)
    for j_ in range(1, n_):
        cx_, cy_, cw_, ch_, ca_ = st_[j_]
        if cw_ >= clean.shape[1] - 2 and ch_ < 1.0 * il:
            continue
        keep_[lab_ == j_] = 1
    yy, xx = np.nonzero(keep_)
    if len(xx) < 0.25 * il * il:
        return "none", 1.0
    clean = keep_
    bx0, bx1, by0, by1 = xx.min(), xx.max(), yy.min(), yy.max()
    if not (1.4 * il <= by1 - by0 + 1 <= 3.4 * il and 0.4 * il <= bx1 - bx0 + 1 <= 1.4 * il):
        return None, 0.0
    sc = brush.match_templates(reg[by0:by1 + 1, bx0:bx1 + 1].astype(bool), il)
    best = max(((sc.get(k, 0.0), k) for k in ("sharp", "flat", "natural")), default=(0.0, None))
    return (best[1], best[0]) if best[0] >= 0.75 else (None, best[0])


def fill_required_accidentals(score, gray=None, staff_groups=None):
    """[v8.20] 마디 안에서 같은 음(보표·음이름·옥타브)이 앞에서 다른 반음으로 바뀐 뒤 표시 없이 다시 나오면:
    원본 머리 왼쪽에 임시표가 찍혀 있으면 그 표시를 넣고(E♮ 뒤의 E♭ — 첫눈 오는 날 만나자 25마디), 찍혀 있지
    않으면 음악 규칙대로 앞 임시표가 이어지는 것이니 음높이를 고친다(G♯ 뒤의 G → G♯ — 성가 194번 12·17마디).
    붙임줄로 이어 온 음은 건너뛴다. 반환: 고친 개수."""
    from score.model import _alter_map
    n = 0
    names = {1: "sharp", -1: "flat", 0: "natural"}
    for m in score.measures:
        amap = _alter_map(score.key_at(m.number))
        grp = (staff_groups or {}).get(m.system) or []
        cur, ours = {}, {}
        for e in sorted(m.elements, key=lambda q: (q.staff_no, q.src_x if q.src_x is not None else 0)):
            if e.kind != "note" or not e.step:
                continue
            k = (e.staff_no, e.step, e.octave)
            want = cur.get(k, amap.get(e.step, 0))
            if e.accidental:
                cur[k] = {"sharp": 1, "flat": -1, "natural": 0}.get(e.accidental, e.alter)
                ours[k] = bool(getattr(e, "acc_recovered", False))
                continue
            if e.alter != want and not getattr(e, "tie_stop", False) and e.alter in names:
                kind, sc = (None, 0.0)
                if gray is not None and e.src_bbox and e.staff_no - 1 < len(grp):
                    ys = grp[e.staff_no - 1]
                    kind, sc = _printed_accidental(gray, m, e, (ys[4] - ys[0]) / 4.0)
                if kind == names[e.alter]:
                    e.accidental = kind
                    n += 1
                elif kind == "none" and k in cur:
                    e.alter = want                 # 머리 왼쪽이 비어 있으면 앞 임시표가 이어진다
                    n += 1
                elif kind is None and k in cur and ours.get(k):
                    # 앞 임시표를 우리가 원본에서 찾아 넣은 것이면 Audiveris는 몰랐으니 이 음의 alter는 앞 표시를
                    # 모르고 매긴 값 — 앞 임시표가 이어진다(성가 194번 12·17마디 G♯ 뒤의 G)
                    e.alter = want
                    n += 1
                elif kind is None and k in cur:
                    # 앞 임시표도 Audiveris가 읽은 것이면 이 음의 다른 alter도 Audiveris가 찍힌 임시표를 보고 매긴
                    # 값이다 — 표시를 넣는다(첫눈 오는 날 만나자 25마디 E♮ 뒤 E♭)
                    e.accidental = names[e.alter]
                    n += 1
            cur[k] = e.alter
    return n


def _find_rect_rests(gray, ys, il, x0, x1):
    """[v8.20] (x0~x1) 구간에서 네모 쉼표(온·2분) 잉크를 찾는다. 반환 [(x, y, w, h, base)].
    꽉 찬 네모(0.35~0.75칸 높이, 0.9~1.7칸 너비)만 남기고(빔은 길고 기울어 걸러짐), 위 변이 줄(오선·덧줄)에
    붙어 매달리면 온쉼표, 아래 변이 줄 위에 앉으면 2분쉼표."""
    H, W = gray.shape[:2]
    ya, yb = int(max(0, ys[0] - 3.0 * il)), int(min(H, ys[4] + 3.0 * il))
    xa, xb = int(max(0, x0)), int(min(W, x1))
    if xb - xa < il:
        return []
    ink = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.8 * il)), max(3, int(0.33 * il))))
    blk = cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
    n, lab, st, _c = cv2.connectedComponentsWithStats(blk, 8)
    out = []
    for j in range(1, n):
        bx, by, bw, bh, area = st[j]
        if not (0.9 * il <= bw <= 1.7 * il and 0.33 * il <= bh <= 0.8 * il):
            continue
        if area < 0.85 * bw * bh:
            continue
        # 위·아래에 이어진 기둥이 있으면 빔·머리 덩어리(쉼표 아님)
        # (빔은 양 끝에 기둥 둘 — 다른 성부 기둥 하나가 쉼표에 닿는 것은 괜찮다: 옹헤야 위 2분쉼표)
        def n_stems(blk_):
            if blk_.size == 0:
                return 0
            c_ = blk_.mean(axis=0) > 0.9
            return sum(1 for i_ in range(len(c_)) if c_[i_] and (i_ == 0 or not c_[i_ - 1]))
        col_up = ink[max(0, by - int(0.8 * il)):by, bx:bx + bw]
        col_dn = ink[by + bh:by + bh + int(0.8 * il), bx:bx + bw]
        if n_stems(col_up) + n_stems(col_dn) >= 2:
            continue
        # 줄(가로로 길게 이어진 잉크)이 위 변 또는 아래 변에 붙어 있는가
        def line_at(r):
            # 줄은 쉼표 밖 양옆으로도 이어진다(쉼표 몸통 행은 안쪽만 차 있음)
            if r < 0 or r >= ink.shape[0]:
                return False
            m_ = max(2, int(0.12 * il))
            lft = ink[r, max(0, bx - m_):bx]
            rgt = ink[r, bx + bw:min(ink.shape[1], bx + bw + m_)]
            return lft.size > 0 and rgt.size > 0 and lft.mean() >= 0.5 and rgt.mean() >= 0.5
        top_line = any(line_at(by + d) for d in (-1, 0, 1, 2))
        bot_line = any(line_at(by + bh - 1 + d) for d in (-2, -1, 0, 1))
        if top_line and not bot_line:
            base = 1
        elif bot_line and not top_line:
            base = 2
        else:
            continue
        out.append((xa + bx, ya + by, int(bw), int(bh), base))
    return out


def split_two_voices_by_stems(score, gray, staff_groups):
    """[v8.20] 한 보표에 두 성부가 기둥 방향으로 나뉘어 있는데(위 성부 기둥 위·아래 성부 기둥 아래) Audiveris가 한 성부로
    읽고, 각 성부의 네모 쉼표(2분·온)는 아예 못 찾은 마디 — 박 합이 우연히 맞아 '맞음'으로 보였다(옹헤야 2·3·6·7…마디:
    위 성부 음표 뒤 2분쉼표, 아래 성부 처음 2분쉼표). 원본에서 네모 쉼표를 찾아, 기둥 방향대로 음을 두 성부로 나누고
    쉼표는 오선 가운데보다 위면 위 성부·아래면 아래 성부에 넣었을 때 두 성부가 모두 마디를 정확히 채우면 받아들인다.
    MusicXML에서도 두 성부로 나뉘어 적힌다. 반환: 알림 문구 목록."""
    from score.model import Element
    from score import editing as ed
    if gray is None:
        return []
    done = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd or bd[1] > 1e8:
            continue
        cap = ed._capacity_of(score, m)
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            mine = [e for e in m.elements if e.staff_no == sn and not e.is_grace]
            if not mine or len({e.voice_no for e in mine}) != 1:
                continue
            notes_ = [e for e in mine if e.kind == "note"]
            dirs = {getattr(e, "stem_dir_img", None) for e in notes_}
            if not ({"up", "down"} <= dirs) or any(getattr(e, "stem_dir_img", None) is None and e.duration_base >= 2
                                                   for e in notes_):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            rests = _find_rect_rests(gray, ys, il, bd[0] + 0.3 * il, bd[1] - 0.3 * il)
            rests = [r for r in rests if not any(
                e.src_bbox and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - (r[0] + r[2] / 2.0)) < 0.6 * il
                and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - (r[1] + r[3] / 2.0)) < 0.6 * il for e in mine)]
            if not rests:
                continue
            mid = ys[2]
            v_up, v_dn = 1, 2

            def qsum(es):
                t, seen = 0.0, set()
                for e in es:
                    if e.kind == "note" and e.chord_group not in (-1, None):
                        if e.chord_group in seen:
                            continue
                        seen.add(e.chord_group)
                    t += e.quarter_length()
                return t
            up_e = [e for e in mine if (e.kind == "note" and e.stem_dir_img == "up")
                    or (e.kind == "rest" and e.src_bbox and e.src_bbox[1] + e.src_bbox[3] / 2.0 < mid)]
            dn_e = [e for e in mine if e not in up_e]
            up_r = [r for r in rests if r[1] + r[3] / 2.0 < mid]
            dn_r = [r for r in rests if r[1] + r[3] / 2.0 >= mid]
            s_up = qsum(up_e) + sum(4.0 / r[4] for r in up_r)
            s_dn = qsum(dn_e) + sum(4.0 / r[4] for r in dn_r)
            if abs(s_up - cap) > 1e-6 or abs(s_dn - cap) > 1e-6:
                continue
            saved = [(e, e.voice_no) for e in mine]
            for e in up_e:
                e.voice_no = v_up
            for e in dn_e:
                e.voice_no = v_dn
            added = []
            for (x, y, w, h, base), v in [(r, v_up) for r in up_r] + [(r, v_dn) for r in dn_r]:
                el = Element(kind="rest", duration_base=base, dotted=False, src_bbox=(int(x), int(y), int(w), int(h)),
                             src_x=int(x), staff_no=sn, voice_no=v)
                el.auto_added = True
                m.elements.append(el)
                added.append(el)
            if ed.measure_status(m, cap) == "ok":
                m.elements.sort(key=lambda e: (e.src_x if e.src_x is not None else 0))
                done.append(m.number)
            else:
                for el in added:
                    m.elements.remove(el)
                for e, v in saved:
                    e.voice_no = v
    return ["기둥 방향으로 두 성부를 나누고 각 성부의 2분·온쉼표를 원본에서 찾아 넣었습니다: "
            + ", ".join(f"{n}마디" for n in sorted(set(done)))] if done else []


def complete_triplets_from_suggestions(score, gray, staff_groups):
    """[v8.20] 셋잇단 셋 중 한 음(주로 오선 아래·가사 쪽 낮은 음)을 Audiveris가 못 읽어 8분 둘만 남고 박 합이 우연히
    맞은 마디(하얀 겨울로 간다 2·6·26마디): 그 음은 '제안 음표'로만 떠 있었다. 같은 보표에서 이웃한 8분 두 음 바로
    뒤(또는 앞)에 제안 음표가 있고, 그 세 음 위(또는 아래)에 셋잇단 숫자 3이 원본에 있으면 제안 음을 넣고 셋을
    셋잇단으로 묶는다(합은 그대로 1박). 반환: 알림 문구 목록."""
    from . import brush
    from score import editing as ed
    sugs = list(getattr(score, "suggestions", None) or [])
    if not sugs or gray is None:
        return []
    H, W = gray.shape[:2]
    done = []
    for q in sugs:
        if q.get("kind") == "grace" or q.get("chord_with") is not None:
            continue
        el = q.get("element")
        if el is None or not el.src_bbox:
            continue
        m = next((mm for mm in score.measures if mm.number == q.get("measure")), None)
        if m is None:
            continue
        grp = (staff_groups or {}).get(m.system) or []
        if el.staff_no - 1 >= len(grp):
            continue
        ys = grp[el.staff_no - 1]
        il = (ys[4] - ys[0]) / 4.0
        cap = ed._capacity_of(score, m)
        if ed.measure_status(m, cap) != "ok":
            continue
        es = sorted((e for e in m.elements if e.staff_no == el.staff_no and not e.is_grace and e.src_bbox
                     and e.voice_no == el.voice_no), key=lambda e: e.src_bbox[0])
        sx = el.src_bbox[0]
        before = [e for e in es if e.src_bbox[0] < sx]
        after = [e for e in es if e.src_bbox[0] > sx]
        for run in (before[-2:], after[:2], before[-1:] + after[:1]):
            if len(run) != 2 or any(e.kind != "note" or e.duration_base != 8 or e.dotted or e.in_triplet
                                    or e.chord_group not in (-1, None) for e in run):
                continue
            trio = sorted(run + [el], key=lambda e: e.src_bbox[0])
            gaps = [b.src_bbox[0] - a.src_bbox[0] for a, b in zip(trio, trio[1:])]
            if max(gaps) > 3.5 * il or min(gaps) < 0.8 * il:
                continue
            xa = int(max(0, trio[0].src_bbox[0] - 0.8 * il))
            xb = int(min(W, trio[-1].src_bbox[0] + trio[-1].src_bbox[2] + 0.8 * il))
            hit = None
            for ya, yb in ((ys[0] - 5.0 * il, ys[0] - 0.1 * il), (ys[4] + 0.1 * il, ys[4] + 5.0 * il)):
                ya, yb = int(max(0, ya)), int(min(H, yb))
                if yb - ya < il:
                    continue
                h_ = brush.find_tuplet3(gray[ya:yb, xa:xb] < 140, il)
                if h_ and h_[0] >= 0.6 and (hit is None or h_[0] > hit[0]):
                    hit = h_
            if hit is None:
                # 숫자 3이 코드 글자(B7 등)와 겹쳐 안 보이면 괄호 양 끝 꺾쇠로(성가 239번과 같은 방법)
                ya, yb = int(max(0, ys[0] - 4.5 * il)), int(ys[0] - 0.15 * il)
                if yb - ya >= il and _tuplet_bracket_hooks(gray[ya:yb, xa:xb] < 140, xa, ya, trio, il):
                    hit = (0.6, 0, 0, True)
            if hit is None:
                continue
            new = accept_suggestion(score, q)
            new.duration_base, new.dotted = 8, False
            for e in [x for x in trio if x is not el] + [new]:
                e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
            if ed.measure_status(m, cap) == "ok":
                m.elements.sort(key=lambda e: (e.src_x if e.src_x is not None else 0))
                done.append(f"{m.number}마디")
            else:
                for e in [x for x in trio if x is not el] + [new]:
                    e.in_triplet = False
                m.elements.remove(new)
            break
    return ["셋잇단 셋 중 못 읽은 음(제안 음표)을 원본의 숫자 3을 보고 넣었습니다: " + ", ".join(done)] if done else []


def _repeat_dots_at(gray, ys, il, xa, xb):
    """[v8.21] (xa~xb) 사이에서 도돌이 점 두 개(오선 2·3번째 칸 가운데, 지름 0.3~0.75칸)를 찾는다. 반환 점들 가운데 x 또는 None."""
    H, W = gray.shape[:2]
    xa, xb = int(max(0, xa)), int(min(W, xb))
    if xb - xa < 3:
        return None
    xs = []
    for k in (1, 2):                         # 위에서 둘째·셋째 칸
        cy = (ys[k] + ys[k + 1]) / 2.0
        y0, y1 = int(cy - 0.42 * il), int(cy + 0.42 * il) + 1
        reg = (gray[y0:y1, xa:xb] < 140).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(reg, 8)
        best = None
        for j in range(1, n):
            bx, by, bw, bh, ar = st[j]
            if not (0.25 * il <= bw <= 0.75 * il and 0.25 * il <= bh <= 0.75 * il and ar >= 0.6 * bw * bh):
                continue
            if by == 0 or by + bh >= reg.shape[0]:
                continue                     # 칸 밖으로 이어지는 것(음표 머리·기둥)
            best = xa + cen[j][0]
        if best is None:
            return None
        xs.append(best)
    if abs(xs[0] - xs[1]) > 0.4 * il:
        return None
    return (xs[0] + xs[1]) / 2.0


def detect_repeat_signs(score, gray, staff_groups):
    """[v8.21] Audiveris가 놓친 도돌이표를 원본의 도돌이 점으로 찾는다 — 끝 마디선 바로 왼쪽에 점 둘이면 '도돌이 끝',
    마디(줄 첫 마디는 조표 뒤) 시작 마디선 바로 오른쪽에 점 둘이면 '도돌이 시작'(성가 295번: 줄마다 |: … :|인데
    끝은 마침줄로, 시작은 아예 못 읽음). 여러 보표 줄은 모든 보표에 점이 있어야 한다. 반환: 알림 문구 목록."""
    if gray is None:
        return []
    ms = sorted(score.measures, key=lambda m: m.number)
    first_of = {}
    for m in ms:
        first_of.setdefault(m.system, m.number)
    ends, starts = [], []
    for m in ms:
        grp = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not grp or not bd:
            continue
        il = (grp[0][4] - grp[0][0]) / 4.0
        if m.end_barline != "repeat_end" and bd[1] < 1e8:   # [v9.74] 오른쪽 끝을 모르는 마디도 '시작'은 본다(성가 295번 3쪽)
            if all(_repeat_dots_at(gray, ys, il, bd[1] - 1.6 * il, bd[1] - 0.05 * il) is not None for ys in grp):
                m.end_barline = "repeat_end"
                ends.append(m.number)
        if not getattr(m, "start_repeat", False):
            firsts = [e.src_bbox[0] for e in m.elements if e.src_bbox]
            x_end = (min(firsts) - 0.2 * il) if firsts else bd[0] + 3 * il
            # 줄 첫 마디: 조표·박자표 뒤의 굵은 선+점 — 첫 기호 왼쪽 4칸 안
            xa = (x_end - 4.0 * il) if first_of.get(m.system) == m.number else bd[0]
            xs = [_repeat_dots_at(gray, ys, il, xa, min(x_end, xa + 4.0 * il)) for ys in grp]
            if all(x is not None for x in xs):
                m.start_repeat = True
                if first_of.get(m.system) == m.number:
                    m.start_repeat_x = float(min(xs) - 1.0 * il)
                starts.append(m.number)
    out = []
    if ends or starts:
        out.append("원본의 도돌이 점으로 도돌이표를 넣었습니다: "
                   + ", ".join([f"{n}마디 끝" for n in ends] + [f"{n}마디 시작" for n in starts]))
    return out


def drop_tall_rests(score, staff_groups):
    """[v9.50] 키가 4칸을 넘는 4분·8분·16분쉼표는 쉼표가 아니다 — 옥타브 2분음표의 두 머리와 기둥을 4분쉼표로 읽은 것
    (하얀 겨울로 간다 37마디, 6.2칸). 지워 두면 뒤 단계가 머리를 다시 찾는다. 반환: 지운 수."""
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            if e.kind == "rest" and e.src_bbox and e.duration_base in (4, 8, 16) and e.staff_no - 1 < len(grp):
                il = (grp[e.staff_no - 1][4] - grp[e.staff_no - 1][0]) / 4.0
                if e.src_bbox[3] > 4.6 * il:
                    m.elements.remove(e)
                    n += 1
    return n


def drop_far_rests(score, staff_groups):
    """[v8.25] 오선에서 2.5칸 넘게 떨어진(가사 줄) 쉼표가 그 성부의 유일한 쉼표·음이 아닌 '덤' 성부를 만들면 가사 글자를
    쉼표로 읽은 것 — 지운다(성가 282 의로운 성 요셉 18마디: 가사 글자를 4분쉼표로 읽어 둘째 성부가 생기고, 그 뒤
    4분음표가 그 성부로 넘어가 첫 성부가 1.5박 모자람). 다성부 쉼표는 덧줄 높이(오선 밖 2칸 안)에 있다. 반환: 지운 수."""
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            if e.kind != "rest" or not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            x, y, w, h = e.src_bbox
            cy = y + h / 2.0
            if ys[0] - 2.5 * il <= cy <= ys[4] + 2.5 * il:
                continue
            others = [q for q in m.elements if q is not e and q.staff_no == e.staff_no and q.voice_no == e.voice_no
                      and q.kind == "rest"]
            # [v9.45] 4.5칸 넘게 떨어진 것은 같은 성부에 다른 쉼표가 있어도 지운다(성가 414번 25마디: 앞줄 글자를 16분쉼표로)
            if others and ys[0] - 4.5 * il <= cy <= ys[4] + 4.5 * il:
                continue
            # 오선 밖 덧줄 음 바로 위·아래 쉼표(다성부)는 둔다
            if any(q.kind == "note" and q.src_bbox and abs(q.src_bbox[0] + q.src_bbox[2] / 2.0 - (x + w / 2.0)) < 1.6 * il
                   and abs(q.src_bbox[1] + q.src_bbox[3] / 2.0 - cy) < 2.2 * il for q in m.elements):
                continue
            m.elements.remove(e)
            n += 1
    return n


def drop_rests_on_text(score, text_items, staff_groups):
    """[v8.21] 오선 밖에서 PDF 글자(절 수 '(7)' 등)와 겹치는 쉼표는 글자를 쉼표로 읽은 것 — 지운다
    (성가 295번 줄 끝 '(7)'·'(6)'을 8분쉼표로 읽어 겹세로줄에 겹쳐 그려짐). 반환: 지운 수."""
    boxes = []
    for it in text_items or []:
        t = (it.get("text") or "").strip()
        if not t or it.get("x0") is None:
            continue
        try:
            x0, x1, y, h = float(it["x0"]), float(it["x1"]), float(it["y"]), float(it.get("h") or 0)
        except (TypeError, ValueError, KeyError):
            continue
        boxes.append((x0, y - 0.3 * h, x1, y + 1.3 * h))
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            if e.kind != "rest" or not e.src_bbox or e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            x, y, w, h = e.src_bbox
            cy = y + h / 2.0
            if ys[0] <= cy <= ys[4]:
                continue
            if any(min(x + w, b[2]) - max(x, b[0]) > 0.3 * w and min(y + h, b[3]) - max(y, b[1]) > 0.3 * h for b in boxes):
                m.elements.remove(e)
                n += 1
    return n


def complete_chord_ties(score, gray, staff_groups):
    """[v8.21] 화음 붙임줄의 빠진 한 가닥: 한 화음의 다른 음들은 다음 화음의 같은 음으로 붙임줄이 이어지는데 한 음만
    없고, 원본에서 그 두 머리 사이(바깥쪽 — 위 음은 위, 아래 음은 아래)에 곡선 잉크가 이어지면 붙임줄을 넣는다.
    Audiveris가 그 짧은 붙임줄을 두 조각(신뢰도 0.39·0.45)으로 읽어 버렸다(싫어도 싫어도 14마디 — 12마디는 한 조각 0.60).
    반환: 넣은 수."""
    from score.model import Arc
    if gray is None:
        return 0
    H, W = gray.shape[:2]
    arcs = list(getattr(score, "arcs", None) or [])
    tied = {(id(a.start), id(a.stop)) for a in arcs if a.kind == "tie"}
    tie_from = {id(a.start) for a in arcs if a.kind == "tie"}
    n = 0
    ms = sorted(score.measures, key=lambda q: q.number)
    for i, m in enumerate(ms):
        grp = (staff_groups or {}).get(m.system) or []
        nxt = ms[i + 1] if i + 1 < len(ms) and ms[i + 1].system == m.system else None
        chords = {}
        for e in m.elements:
            if e.kind == "note" and e.chord_group not in (-1, None) and e.src_bbox:
                chords.setdefault(e.chord_group, []).append(e)
        for cg, mem in chords.items():
            if len(mem) < 2 or not any(id(e) in tie_from for e in mem):
                continue
            # 다음 화음: 같은 마디 뒤쪽 또는 다음 마디 첫 화음
            x_me = mem[0].src_bbox[0]
            pool = [e for e in m.elements if e.kind == "note" and e.src_bbox and e.src_bbox[0] > x_me + 5]
            if not pool and nxt is not None:
                pool = [e for e in nxt.elements if e.kind == "note" and e.src_bbox]
            if not pool:
                continue
            x_next = min(e.src_bbox[0] for e in pool)
            nchord = [e for e in pool if abs(e.src_bbox[0] - x_next) < 10]
            top = min(mem, key=lambda e: e.src_bbox[1])
            for e in mem:
                if id(e) in tie_from:
                    continue
                tgt = next((q for q in nchord if q.step == e.step and q.octave == e.octave and q.staff_no == e.staff_no), None)
                if tgt is None or (id(e), id(tgt)) in tied or e.staff_no - 1 >= len(grp):
                    continue
                ys = grp[e.staff_no - 1]
                il = (ys[4] - ys[0]) / 4.0
                above = e is top
                hy = e.src_bbox[1] + e.src_bbox[3] / 2.0
                xa = int(e.src_bbox[0] + e.src_bbox[2] + 0.1 * il)
                xb = int(tgt.src_bbox[0] - 0.1 * il)
                if xb - xa < 0.6 * il:
                    continue
                ya, yb = (int(hy - 1.6 * il), int(hy - 0.35 * il)) if above else (int(hy + 0.35 * il), int(hy + 1.6 * il))
                ya, yb = max(0, ya), min(H, yb)
                reg = gray[ya:yb, xa:xb] < 140
                # 오선(가로로 꽉 찬 줄)은 빼고 본다
                full = reg.mean(axis=1) > 0.9
                reg[full, :] = False
                cols = reg.any(axis=0)
                if cols.mean() >= 0.8:
                    a = Arc(start=e, stop=tgt, kind="tie", above=above)
                    score.arcs.append(a)
                    e.tie_start, tgt.tie_stop = True, True
                    tied.add((id(e), id(tgt)))
                    n += 1
    return n


def _beam_levels_between(gray, a, b, il):
    """[v8.25] 두 음 머리 사이 가운데 세로줄에서 빔 줄 수(굵은 띠 수)를 센다 — 기둥 정보(.omr)가 없어도 된다.
    머리 위쪽(기둥 위)과 아래쪽(기둥 아래) 4.5칸 안을 보고 띠가 있는 쪽을 쓴다. 0 = 못 찾음."""
    if not (a.src_bbox and b.src_bbox):
        return 0
    H, W = gray.shape[:2]
    xa = a.src_bbox[0] + a.src_bbox[2] / 2.0
    xb = b.src_bbox[0] + b.src_bbox[2] / 2.0
    xm = int(round((xa + xb) / 2.0))
    if not (2 <= xm < W - 2):
        return 0
    top = min(a.src_bbox[1], b.src_bbox[1])
    bot = max(a.src_bbox[1] + a.src_bbox[3], b.src_bbox[1] + b.src_bbox[3])
    best = 0
    for y0, y1 in ((int(top - 4.5 * il), int(top - 0.3 * il)), (int(bot + 0.3 * il), int(bot + 4.5 * il))):
        y0, y1 = max(0, y0), min(H, y1)
        if y1 - y0 < 3:
            continue
        col = (gray[y0:y1, xm - 1:xm + 2] < 140).all(axis=1)
        n = run = 0
        for v in list(col) + [False]:
            if v:
                run += 1
            else:
                if 0.25 * il <= run <= 1.1 * il:
                    n += 1
                run = 0
        best = max(best, n)
    return best


def mark_absent_clefs(score, gray, staff_groups):
    """[v9.41] 원본에 음자리표가 아예 찍히지 않은 줄(성가 292번)은 그리지 않는다 — header_x[줄][보표]["noclef"].
    Audiveris도 못 읽었고(clef 자리 없음), 첫 음 왼쪽에 높이 2.8칸·너비 1.1칸 넘는 덩어리도 없을 때만. 음높이 계산은 그대로."""
    n_done = 0
    if gray is None:
        return 0
    hx = getattr(score, "header_x", None)
    if hx is None:
        hx = {}
        score.header_x = hx
    H, W = gray.shape[:2]
    first = {}
    for m in score.measures:
        if m.system not in first or m.number < first[m.system].number:
            first[m.system] = m
    for line, m in first.items():
        for sn, ys in enumerate((staff_groups or {}).get(line) or [], 1):
            d = (hx.get(line) or {}).get(sn) or {}
            if d.get("clef") is not None:
                continue
            fx = [e.src_bbox[0] for e in m.elements if e.src_bbox and e.staff_no == sn]
            if not fx:
                continue
            il = (ys[4] - ys[0]) / 4.0
            xb = int(min(fx) - 0.15 * il)
            xa = int(max(0, xb - 12 * il))
            ya, yb = int(max(0, ys[0] - 1.5 * il)), int(min(H, ys[4] + 1.5 * il))
            if xb - xa < 1.0 * il:
                continue
            ink = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            hw = max(1, int(round(il * 0.1)))
            line_ink = 0
            for ly in ys:
                r = int(round(ly - ya))
                band = ink[max(0, r - hw):r + hw + 1]
                line_ink += int(band.any(axis=0).sum() >= 0.8 * il)
                band[:] = 0
            if line_ink < 4:                               # 오선 자체가 안 보이면(좌표가 어긋남) 판단하지 않는다
                continue
            ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((max(3, int(il * 0.35)), 1), np.uint8))
            n, _lab, stt, _c = _ccs(ink, 8)
            if any(stt[j][3] >= 2.8 * il and stt[j][2] >= 1.1 * il for j in range(1, n)):
                continue
            hx.setdefault(line, {}).setdefault(sn, {})["noclef"] = 1.0
            n_done += 1
    return n_done


def recover_header_key(score, gray, staff_groups):
    """[v9.41] 음자리표가 없는 줄의 조표(성가 292번: 첫 줄에 ♭만) — Audiveris는 음자리표가 없으면 조표도 읽지 않아 시♭이 시로 연주된다.
    첫 줄에서 같은 임시표가 조표 자리(♭은 셋째 줄, ♯은 맨 윗줄)부터 이어질 때만 받는다. 조표가 없는 뒤 줄은 "nokey"(그리지 않음).
    mark_absent_clefs 다음, 음을 되살리는 단계 앞에 부른다. 반환: 알림 문구 목록."""
    from . import brush
    from score.model import _alter_map
    hx = getattr(score, "header_x", None) or {}
    if gray is None or not score.measures or score.fifths or any(m.key_change is not None for m in score.measures):
        return []
    H, W = gray.shape[:2]
    first = {}
    for m in score.measures:
        if m.system not in first or m.number < first[m.system].number:
            first[m.system] = m
    found = {}
    for line, m in first.items():
        for sn, ys in enumerate((staff_groups or {}).get(line) or [], 1):
            if not ((hx.get(line) or {}).get(sn) or {}).get("noclef"):
                continue
            il = (ys[4] - ys[0]) / 4.0
            fx = [e.src_bbox[0] for e in m.elements if e.src_bbox and e.staff_no == sn]
            if not fx:
                continue
            xb = int(min(fx) - 0.15 * il)
            xa = int(max(0, xb - 12 * il))
            ya, yb = int(max(0, ys[0] - 2.0 * il)), int(min(H, ys[4] + 1.0 * il))
            reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.2 * il)), 1))
            wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, hk)
            thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(2, int(0.28 * il)), 1), np.uint8))
            clean = reg & ~(wide & ~thick & 1)
            n, _lab, st, _c = _ccs(clean, 8)
            got = []
            for j in sorted(range(1, n), key=lambda j: st[j][0]):
                bx, by, bw, bh, _ar = [int(v) for v in st[j]]
                if not (1.7 * il <= bh <= 3.4 * il and 0.5 * il <= bw <= 1.35 * il):
                    continue
                sc = brush.match_templates(reg[by:by + bh, bx:bx + bw].astype(bool), il)
                v, k = max((sc.get(k, 0.0), k) for k in ("sharp", "flat", "natural"))
                if v >= 0.75 and k != "natural":
                    got.append((k, xa + bx, bw, ya + by, bh))
            if not got or len({g[0] for g in got}) != 1 or len(got) > 7:
                hx[line][sn]["nokey"] = 1.0
                continue
            k, _x, _w, y, h = got[0]
            ok = (0.2 * il <= y + h - ys[2] <= 1.1 * il) if k == "flat" else abs(y + h / 2.0 - ys[0]) <= 0.5 * il
            if not ok:
                hx[line][sn]["nokey"] = 1.0
                continue
            found[(line, sn)] = len(got) if k == "sharp" else -len(got)
            hx[line][sn]["key"] = float(got[0][1])
            hx[line][sn]["key_w"] = float(got[-1][1] + got[-1][2] - got[0][1])
    l0 = min(first)
    vals = {v for (line, _sn), v in found.items() if line == l0}
    if len(vals) != 1:
        return []
    f = vals.pop()
    score.fifths = f
    amap = _alter_map(f)
    for m in score.measures:
        seen = set()
        for e in sorted((q for q in m.elements if q.kind == "note"), key=lambda q: q.src_x):
            key = (e.staff_no, e.step, e.octave)
            if e.accidental:
                seen.add(key)
            elif key not in seen:
                e.alter = amap.get(e.step, 0)
    return [f"음자리표가 없는 줄의 조표({'♯' if f > 0 else '♭'} {abs(f)}개)를 원본에서 읽어 음높이에 반영했습니다"]


def drop_stem_tip_heads(score, staff_groups):
    """[v9.43] 기둥 끝(머리 반대쪽)에 붙은 가짜 화음 음을 지운다 — 코드 글자와 빔이 겹친 덩어리를 머리로 읽은 것(성가 241번 16마디:
    'Am'의 m과 빔). 화음이라도 기둥은 맨 끝 머리에서 2칸 넘게 더 뻗으므로, 0.8칸도 남지 않으면 머리가 아니다. 길이는 그대로다."""
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        by = {}
        for e in m.elements:
            if e.kind == "note" and not e.is_grace and e.src_bbox and getattr(e, "src_stem", None) \
                    and getattr(e, "chord_group", -1) not in (-1, None) and e.staff_no - 1 < len(grp):
                by.setdefault((e.staff_no, e.chord_group), []).append(e)
        for (sn, _cg), g in by.items():
            if len(g) < 2:
                continue
            il = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
            cy = lambda e: e.src_bbox[1] + e.src_bbox[3] / 2.0
            top, bot = min(e.src_stem[1] for e in g), max(e.src_stem[2] for e in g)
            hi, lo = min(g, key=cy), max(g, key=cy)
            if cy(lo) - cy(hi) < 2.0 * il or max(abs(e.src_stem[0] - g[0].src_stem[0]) for e in g) > 0.3 * il:
                continue
            # 기둥이 두 머리 사이에만 있다 → 줄기 방향은 머리 옆면으로: 위 기둥이면 머리 오른쪽, 아래 기둥이면 왼쪽
            sx = g[0].src_stem[0]
            n_right = sum(1 for e in g if abs(e.src_bbox[0] + e.src_bbox[2] - sx) < abs(e.src_bbox[0] - sx))
            if n_right == len(g) and cy(hi) - top < 0.8 * il:
                bad = hi
            elif n_right == 0 and bot - cy(lo) < 0.8 * il:
                bad = lo
            else:
                continue
            m.elements[:] = [e for e in m.elements if e is not bad]
            rest = [e for e in g if e is not bad]
            if len(rest) == 1:
                rest[0].chord_group = -1
            out.append(m.number)
    return ["기둥 끝에 잘못 붙은 가짜 음(코드 글자와 빔이 겹친 것)을 지웠습니다: "
            + ", ".join(f"{n}마디" for n in out)] if out else []


def recover_covered_sharps(score, gray, staff_groups):
    """[v9.44] 가사 글자와 겹친 ♯(성가 231번 13마디) — 덩어리로는 모양을 알 수 없으므로 ♯ 글꼴 모양이 원본 잉크에 빠짐없이
    (0.93 이상) 덮이는지, 네 귀의 빈칸이 비어 있는지 본다. 머리 왼쪽 0.05~0.75칸, 세로는 머리 가운데."""
    from . import brush
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        els = [e for e in m.elements if e.kind == "note" and e.src_bbox and e.staff_no - 1 < len(grp)]
        for e in els:
            if e.accidental or e.is_grace or e.alter == 1 or getattr(e, "chord_group", -1) not in (-1, None):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            cy = e.src_bbox[1] + e.src_bbox[3] / 2.0
            low = cy >= ys[4] + 0.4 * il                   # 오선 아래(가사와 겹치는 자리)
            # [v9.60] 오선 안은 이음줄이 ♯을 가로지를 때만(강 건너 봄이 오듯 22마디) — 더 빈틈없이 덮여야 하고 위·아래가 모두 깨끗해야 한다
            if not low and not any(getattr(a_, "src_curve", None) and a_.src_curve[0] < e.src_bbox[0] - 0.4 * il
                                   and a_.src_curve[6] > e.src_bbox[0] - 1.0 * il
                                   and abs(min(a_.src_curve[1::2], key=lambda v: abs(v - cy)) - cy) < 2.2 * il for a_ in score.arcs):
                continue
            t = brush._template("\uE262", 4 * il)
            if t is None:
                continue
            t = np.asarray(t) > 0
            th, tw = t.shape
            best = (0.0, 0, 0)
            for dx in range(int(0.05 * il), int(0.75 * il) + 1):
                x = int(e.src_bbox[0] - dx - tw)
                for dy in range(-int(0.15 * il), int(0.15 * il) + 1):
                    y = int(round(cy - th / 2.0)) + dy
                    if x < 0 or y < 0 or y + th > H or x + tw > W:
                        continue
                    r = gray[y:y + th, x:x + tw] < 140
                    cov = (cv2.dilate(r.astype(np.uint8), np.ones((3, 3), np.uint8))[t] > 0).mean()
                    if cov > best[0]:
                        best = (cov, x, y)
            if best[0] < (0.93 if low else 0.96):
                continue
            _c, x, y = best
            r = gray[y:y + th, x:x + tw] < 140
            far = ~cv2.dilate(t.astype(np.uint8), np.ones((max(3, int(0.2 * il)),) * 2, np.uint8)).astype(bool)
            up = far.copy()
            up[th // 2:] = False                           # 가사가 덮지 않는 위쪽 절반은 깨끗해야 한다
            if not low:                                    # 오선 줄은 빼고 센다
                for ly in ys:
                    k_ = int(round(ly - y))
                    if -2 <= k_ < th + 2:
                        far[max(0, k_ - 2):max(0, k_ + 3)] = False
                up &= far
                strokes = [r[:, c_].mean() for c_ in range(tw)]
                if sorted(strokes)[-2] < 0.7:
                    continue
            if up.sum() and r[up].mean() > 0.12:
                continue
            old = e.alter
            e.accidental, e.alter, e.acc_recovered = "sharp", 1, True
            e.acc_dx = float(x + tw / 2.0 - (e.src_bbox[0] + e.src_bbox[2] / 2.0))
            for o in els:
                if o.src_x > e.src_x and o.staff_no == e.staff_no and o.step == e.step and o.octave == e.octave \
                        and not o.accidental and o.alter == old:
                    o.alter = 1
            out.append(f"{m.number}마디 {e.step}♯")
    return ["가사 글자와 겹쳐 읽히지 않은 임시표를 넣었습니다: " + ", ".join(out)] if out else []


def shift_key_change_to_line_head(score, gray, staff_groups):
    """[v9.44] 줄 머리에 찍힌 조바꿈을 Audiveris가 앞줄 끝 마디에 붙인 것을 되돌린다(성가 504-1번: 9마디 줄 머리 → 8마디).
    그 마디의 마디선과 첫 음 사이에 임시표 크기 잉크가 없고, 다음 마디가 줄 머리이며 그 줄에 조표가 읽힌 때만."""
    hx = getattr(score, "header_x", None) or {}
    ms = sorted(score.measures, key=lambda q: q.number)
    out = []
    for a, b in zip(ms, ms[1:]):
        if a.key_change is None or b.key_change is not None or a.system == b.system or a is ms[0]:
            continue
        p = next((q for q in ms if q.number == a.number - 1), None)
        if p is None or p.system != a.system or not any(d.get("key") is not None for d in (hx.get(b.system) or {}).values()):
            continue
        bd = getattr(a, "_src_bounds", None)
        grp = (staff_groups or {}).get(a.system) or []
        if not bd or not grp:
            continue
        ink = False
        for sn, ys in enumerate(grp, 1):
            il = (ys[4] - ys[0]) / 4.0
            fx = [e.src_bbox[0] for e in a.elements if e.src_bbox and e.staff_no == sn]
            if not fx:
                continue
            xa, xb = int(bd[0] + 0.3 * il), int(min(fx) - 0.1 * il)
            if xb - xa < 3:
                continue
            band = np.concatenate([gray[int(ys[k] + 0.15 * il):int(ys[k + 1] - 0.15 * il), xa:xb] for k in range(4)])
            ink = ink or (band < 140).any(axis=0).sum() >= 0.4 * il
        if ink:
            continue
        b.key_change, a.key_change = a.key_change, None
        from score.model import _alter_map
        am = _alter_map(score.key_at(a.number))
        seen = {}
        for e in sorted((q for q in a.elements if q.kind == "note"), key=lambda q: q.src_x):
            k = (e.staff_no, e.step, e.octave)
            if e.accidental:
                seen[k] = e.alter
            else:
                e.alter = seen.get(k, am.get(e.step, 0))
        out.append(f"{b.number}마디")
    return ["줄 머리의 조바꿈을 제자리로 옮겼습니다: " + ", ".join(out)] if out else []


def mark_key_cancellations(score, gray, staff_groups):
    """[v9.44] 줄 머리 조바꿈 앞에 찍힌 제자리표(성가 504-1번 9마디: ♮♮♭) — 음자리표와 새 조표 사이 잉크 폭이 없어지는
    임시표 수와 맞으면 그 왼쪽 끝을 header_x[줄][보표]["cancel_x"]에 적어 그리게 한다. 반환: 찾은 수."""
    hx = getattr(score, "header_x", None) or {}
    ms = sorted(score.measures, key=lambda q: q.number)
    n = 0
    for a, b in zip(ms, ms[1:]):
        if b.key_change is None or a.system == b.system:
            continue
        old, new = score.key_at(a.number), b.key_change
        gone = abs(old) if (old > 0) != (new > 0) else max(0, abs(old) - abs(new))
        if not old or not gone:
            continue
        for sn, d in (hx.get(b.system) or {}).items():
            grp = (staff_groups or {}).get(b.system) or []
            if d.get("key") is None or d.get("clef") is None or sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            xk = int(d["key"] - 0.05 * il)
            xa = int(d["clef"] + 0.9 * il)
            if xk - xa < 0.6 * il:
                continue
            band = np.concatenate([gray[int(ys[k] + 0.15 * il):int(ys[k + 1] - 0.15 * il), xa:xk] for k in range(4)])
            cols = (band < 140).any(axis=0)
            left, gap = None, 0
            for c in range(len(cols) - 1, -1, -1):
                if cols[c]:
                    left, gap = c, 0
                else:
                    gap += 1
                    if gap > 0.5 * il:
                        break
            if left is None or not 0.55 * gone * il <= len(cols) - left <= (1.15 * gone + 0.3) * il:
                continue
            d["cancel_x"] = float(xa + left)
            n += 1
    return n


def refine_beam_lines(score, gray, staff_groups):
    """[v9.44] 코드 글자·숫자가 겹쳐 Audiveris가 빔을 두껍거나 얇게, 0.2~0.6칸 어긋나게 잰 것(성가 504-1·510·204·514번).
    8분음표 묶음의 바깥 빔 가장자리를 원본에서 직선으로 다시 재어, 뚜렷이 다르면 그 자리로 바꾼다. 반환: 고친 묶음 수."""
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        by = {}
        for e in m.elements:
            if e.kind == "note" and not e.is_grace and e.src_bbox and e.staff_no - 1 < len(grp) \
                    and e.beam_group not in (-1, None) and getattr(e, "src_stem", None):
                by.setdefault((e.staff_no, e.beam_group), []).append(e)
        for (sn, _g), g in by.items():
            if any(e.duration_base not in (8, 16) for e in g) or any(e.chord_group not in (-1, None) for e in g):
                continue
            mixed = any(e.duration_base != 8 for e in g)   # [v9.62] 점8분+16분(성가 503번 36마디: D7이 겹친 빔)도 바깥 빔을 다시 잰다
            if mixed and all(e.duration_base == 16 for e in g):
                continue
            g.sort(key=lambda e: e.src_stem[0])
            a, b = g[0], g[-1]
            il = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
            bms = [q for e in g for q in (getattr(e, "src_beams", None) or [])]
            if len(g) < 2 or b.src_stem[0] - a.src_stem[0] < 0.9 * il:
                continue
            ups = {(e.src_bbox[1] + e.src_bbox[3] / 2.0) > (e.src_stem[1] + e.src_stem[2]) / 2.0 for e in g}
            if len(ups) != 1:
                continue
            up = ups.pop()
            fit = _fit_beam_edge(gray, a, b, il, up)
            if fit is None or fit[2] < (0.7 if bms else 0.6):
                continue
            k, c, _r, th = fit
            if bms:                                        # 빔 자리를 전혀 모르는 묶음(504-1번 16마디)은 그대로 받는다
                q = max(bms, key=lambda t: abs(t[2] - t[0]))
                edge = -q[4] / 2.0 if up else q[4] / 2.0
                d = max(abs(q[1] + edge - (k * q[0] + c)), abs(q[3] + edge - (k * q[2] + c)))
                if not 0.14 * il <= d <= 0.9 * il:
                    continue
            xa, xb = a.src_stem[0], b.src_stem[0]
            off = th / 2.0 if up else -th / 2.0
            bm = (float(xa), float(k * xa + c + off), float(xb), float(k * xb + c + off), float(th))
            inner = []
            if mixed:
                if not bms:
                    continue
                dy_ = (k * (q[0] + q[2]) / 2.0 + c) - ((q[1] + q[3]) / 2.0 + edge)
                inner = [(id(e), [(t[0], t[1] + dy_, t[2], t[3] + dy_, t[4]) for t in (getattr(e, "src_beams", None) or [])
                                  if t != q]) for e in g]
            for e in g:
                e.src_beams = [bm] + next((v for i_, v in inner if i_ == id(e)), [])
                s = list(e.src_stem)
                s[1 if up else 2] = float(k * s[0] + c)
                e.src_stem = tuple(s)
            n += 1
    return n


def _fit_beam_edge(gray, a, b, il, up):
    """두 기둥 사이에서 빔 바깥 가장자리 직선. 반환 (기울기, 절편, 맞은 열의 비율, 두께) 또는 None."""
    H, W = gray.shape[:2]
    i = 1 if up else 2
    xa, xb, ta, tb = a.src_stem[0], b.src_stem[0], a.src_stem[i], b.src_stem[i]
    pts = []
    N = 41
    for f in np.linspace(0.05, 0.95, N):
        x = int(round(xa + (xb - xa) * f))
        yc = ta + (tb - ta) * f + (0.25 if up else -0.25) * il
        y0, y1 = int(max(0, yc - 1.2 * il)), int(min(H, yc + 1.2 * il))
        if not 1 <= x < W - 1 or y1 - y0 < 5:
            return None
        col = (gray[y0:y1, x - 1:x + 2] < 140).all(axis=1)
        st = None
        best = None
        for k, v in enumerate(list(col) + [False]):
            if v and st is None:
                st = k
            elif not v and st is not None:
                if 0.3 * il <= k - st <= 0.75 * il:
                    dist = abs((st + k) / 2.0 + y0 - yc)
                    if best is None or dist < best[0]:
                        best = (dist, y0 + (st if up else k), k - st)
                st = None
        if best:
            pts.append((x, best[1], best[2]))
    if len(pts) < 0.5 * N:
        return None
    p = np.array(pts, float)
    # 가장 많은 열이 놓이는 직선(글자가 겹친 열은 튄다)
    best = (0, 0.0, 0.0)
    for s0 in range(0, len(p) - 1, 2):
        for s1 in range(len(p) - 1, s0 + max(3, len(p) // 4), -2):
            k = (p[s1, 1] - p[s0, 1]) / (p[s1, 0] - p[s0, 0])
            c = p[s0, 1] - k * p[s0, 0]
            cnt = int((np.abs(p[:, 1] - (k * p[:, 0] + c)) <= 1.5).sum())
            if cnt > best[0]:
                best = (cnt, k, c)
    ok = np.abs(p[:, 1] - (best[1] * p[:, 0] + best[2])) <= 1.5
    if ok.sum() < 6:
        return None
    k, c = np.polyfit(p[ok, 0], p[ok, 1], 1)
    return float(k), float(c), ok.sum() / float(N), float(np.median(p[ok, 2]))


def recover_short_ties(score, gray, staff_groups):
    """[v9.45] 바짝 붙은 같은 음 사이의 짧고 볼록한 붙임줄(성가 430번 5마디: 폭 1.2칸·높이 1칸) — 너무 볼록해 다른 단계가
    글자 획으로 보고 버렸다. 두 머리 사이(2.2칸 이하)에만 있고, 활 모양이며, 양 끝이 머리 높이일 때."""
    from score.model import Arc
    have = {(id(a.start), id(a.stop)) for a in score.arcs}
    n = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        rows = {}
        for e in m.elements:
            if e.src_bbox and not e.is_grace and e.staff_no - 1 < len(grp):
                rows.setdefault((e.staff_no, e.voice_no), []).append(e)
        for (sn, _v), es in rows.items():
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            es.sort(key=lambda e: e.src_bbox[0])
            for a, b in zip(es, es[1:]):
                if a.kind != "note" or b.kind != "note" or (a.step, a.octave, a.alter or 0) != (b.step, b.octave, b.alter or 0) \
                        or a.tie_start or b.tie_stop or (id(a), id(b)) in have or b.accidental:
                    continue
                x0, x1 = a.src_bbox[0] + a.src_bbox[2], b.src_bbox[0]
                g = x1 - x0
                if not 0.7 * il <= g <= 2.2 * il:
                    continue
                cy = a.src_bbox[1] + a.src_bbox[3] / 2.0
                for above in (True, False):
                    ya, yb = (int(cy - 1.9 * il), int(cy + 0.25 * il)) if above else (int(cy - 0.25 * il), int(cy + 1.9 * il))
                    xa, xb = int(x0 + 1), int(x1 - 1)
                    if ya < 0 or yb >= gray.shape[0] or xb - xa < 5:
                        continue
                    reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
                    lt = max(1, int(round(0.08 * il)))
                    for ly in ys:                          # 오선 걷기(위아래에 잉크가 없는 열만)
                        r0, r1 = int(round(ly)) - lt - ya, int(round(ly)) + lt - ya
                        if r1 < 1 or r0 < 1 or r1 >= reg.shape[0] - 1:
                            continue
                        c = (reg[r0 - 1] == 0) & (reg[r1 + 1] == 0)
                        reg[r0:r1 + 1, c] = 0
                    nn, lab, st, _c = _ccs(reg, 8)
                    js = [j for j in range(1, nn) if st[j][2] >= 0.7 * (xb - xa)]
                    if len(js) != 1:
                        continue
                    yy, xx = np.nonzero(lab == js[0])
                    ux = np.unique(xx)
                    ym = np.array([yy[xx == q].mean() for q in ux])
                    th = np.array([(xx == q).sum() for q in ux])
                    mid = slice(int(0.25 * len(ux)), max(int(0.75 * len(ux)), int(0.25 * len(ux)) + 3))
                    if np.median(th[mid]) > 0.3 * il:
                        continue
                    peak = ym[mid].min() if above else ym[mid].max()
                    ends = (ym[:2].mean(), ym[-2:].mean())
                    sag = (min(ends) - peak) if above else (peak - max(ends))
                    if not 0.25 * il <= sag <= 1.5 * il or abs(ends[0] - ends[1]) > 0.5 * il:
                        continue
                    k = int(np.argmin(ym) if above else np.argmax(ym))
                    if not 0.25 <= k / float(len(ux)) <= 0.75:
                        continue
                    gx1, gx2 = float(xa + ux[0]), float(xa + ux[-1])
                    gy1, gy2 = float(ya + ends[0]), float(ya + ends[1])
                    cyc = (peak + ya - 0.125 * (gy1 + gy2)) / 0.75
                    d = gx2 - gx1
                    arc = Arc(start=a, stop=b, kind="tie", above=above)
                    arc.src_above, arc.auto_added = above, True
                    arc.src_curve = (gx1, gy1, gx1 + 0.12 * d, cyc, gx2 - 0.12 * d, cyc, gx2, gy2)
                    _mark_arc(arc)
                    score.arcs.append(arc)
                    n += 1
                    break
    return n


def find_line_edge_marks(score, gray, staff_groups):
    """[v9.45] 그리기만 하면 되는 줄 끝·줄 머리 세로줄을 원본 자리에 적는다(measure.nav, symbol_only).
    · line_bar: 줄 머리 조표와 첫 음 사이에 찍힌 마디선(성가 186번 둘째 줄)
    · repeat_tail: 줄 끝에 찍힌 도돌이 시작(굵은선·가는선·점 둘) — 성가 330번 둘째 줄. 다음 마디의 start_repeat_silent로
      재생·MusicXML에도 반영한다(다음 줄 머리에는 그려져 있지 않으므로 그리지 않는다)."""
    hx = getattr(score, "header_x", None) or {}
    ms = sorted(score.measures, key=lambda q: q.number)
    H, W = gray.shape[:2]
    ink = gray < 140
    n = 0
    for i, m in enumerate(ms):
        grp = (staff_groups or {}).get(m.system) or []
        if len(grp) != 1:
            continue
        ys = grp[0]
        il = (ys[4] - ys[0]) / 4.0
        t, b = int(round(ys[0])), int(round(ys[4]))
        if il < 8 or b >= H:
            continue
        bd = getattr(m, "_src_bounds", None)
        if i == 0 or ms[i - 1].system != m.system:
            d = (hx.get(m.system) or {}).get(1) or {}
            fx = [e.src_bbox[0] for e in m.elements if e.src_bbox]
            left = d["key"] + (d.get("key_w") or il) + 0.15 * il if d.get("key") is not None else \
                d["clef"] + 1.7 * il if d.get("clef") is not None else None
            if left is not None and fx and not getattr(m, "start_repeat", False) and d.get("time") is None \
                    and min(fx) - left > 0.6 * il:
                xa, xb = int(left), int(min(fx) - 0.3 * il)
                cols = np.nonzero(ink[t:b + 1, xa:xb].mean(axis=0) >= 0.97)[0]
                if len(cols) and cols[-1] - cols[0] <= 0.25 * il:
                    x0, x1 = xa + cols[0], xa + cols[-1]
                    up = ink[max(0, t - int(0.7 * il)):t - int(0.15 * il), x0:x1 + 1]
                    dn = ink[b + int(0.15 * il) + 1:b + int(0.7 * il), x0:x1 + 1]
                    side = [float(ink[int(ys[k] + 0.2 * il):int(ys[k + 1] - 0.2 * il), int(x1 + 2):int(x1 + 0.3 * il) + 1].mean())
                            for k in range(4)]
                    if not up.any() and not dn.any() and max(side) < 0.1:
                        m.nav = list(getattr(m, "nav", None) or []) + [
                            {"kind": "line_bar", "x": float((x0 + x1) / 2.0), "y": float(ys[0]), "h": float(ys[4] - ys[0]),
                             "hw": float(x1 - x0 + 1), "symbol_only": True}]
                        n += 1
        if i + 1 < len(ms) and ms[i + 1].system != m.system and bd and bd[1] < 1e8 and m.end_barline != "repeat_end" \
                and not getattr(ms[i + 1], "start_repeat", False):
            xe = int(min(W - 1, bd[1] + 3.0 * il))
            xs_ = int(max(0, bd[1] - 1.5 * il))
            cy2, cy3 = (ys[1] + ys[2]) / 2.0, (ys[2] + ys[3]) / 2.0
            nn, _l, st, cc = _ccs(ink[int(ys[1] + 0.12 * il):int(ys[3] - 0.12 * il), xs_:xe].astype(np.uint8), 8)
            full = np.nonzero(ink[t:b + 1, xs_:xe].mean(axis=0) >= 0.97)[0]
            runs = []
            for c in full:
                if runs and c - runs[-1][1] <= 1:
                    runs[-1][1] = c
                else:
                    runs.append([c, c])
            thick = [r for r in runs if r[1] - r[0] + 1 >= 0.35 * il]
            thin = [r for r in runs if r[1] - r[0] + 1 < 0.3 * il]
            if len(thick) != 1 or not any(0 < r[0] - thick[0][1] <= 0.8 * il for r in thin):
                continue
            tn = min((r for r in thin if r[0] > thick[0][1]), key=lambda r: r[0])
            rows_ = []
            for cy in (cy2, cy3):                          # 점 둘: 가는선 오른쪽 0.9칸 안, 둘째·셋째 칸 가운데
                box = ink[int(cy - 0.35 * il):int(cy + 0.35 * il), xs_ + tn[1] + 2:xs_ + tn[1] + int(1.0 * il)]
                cols = np.nonzero(box.sum(axis=0) >= 0.25 * il)[0]
                rows_.append((cols, box.sum()))
            top = ink[int(ys[0] + 0.2 * il):int(ys[1] - 0.2 * il), xs_ + tn[1] + 2:xs_ + tn[1] + int(1.0 * il)]
            if any(len(c) < 0.15 * il for c, _s in rows_):
                continue
            free = [c for c in rows_[0][0] if c < top.shape[1] and not top[:, c].all()]
            if len(free) < 0.12 * il:
                continue
            closing = [r for r in thin if r[0] > tn[1]]
            c0, c1 = xs_ + tn[1] + 2 + free[0], xs_ + tn[1] + 2 + free[-1]
            m.nav = list(getattr(m, "nav", None) or []) + [
                {"kind": "repeat_tail", "x": float(c0 + 0.2 * il), "y": float(ys[0]), "h": float(ys[4] - ys[0]),
                 "hw": float(xs_ + (closing[-1][0] + closing[-1][1]) / 2.0) if closing else None, "symbol_only": True}]
            ms[i + 1].start_repeat_silent = True
            n += 1
    return n


def recover_trailing_rests(score, gray, staff_groups):
    """[v9.44] 마디선 없이 두 마디가 이어 찍힌 끝 마디의 쉼표(성가 264번 32마디: 점2분·4분 뒤 4분쉼표 둘) — 박이 이미 넘쳐
    있어 '부족한 마디'만 보는 recover_rests가 보지 않았다. 마지막 음 뒤에 또렷한(0.78 이상) 쉼표가 있고, 넣은 합이
    박자의 정수 배가 될 때만."""
    from . import brush
    from score import editing as ed
    from score.model import Element
    out = []
    st = ed.validate(score)
    for m in score.measures:
        s = st.get(m.number)
        bd = getattr(m, "_src_bounds", None)
        grp = (staff_groups or {}).get(m.system) or []
        last = m is max(score.measures, key=lambda q: q.number)      # [v9.45] 곡 끝 마디의 남는 쉼표(성가 405번 20마디)
        if not s or (s[0] != "over" and not last) or getattr(m, "free_meter", False) or not bd or len(grp) != 1:
            continue
        mine = [e for e in m.elements if e.src_bbox and not e.is_grace]
        if not mine or len({e.voice_no for e in mine}) != 1:
            continue
        ys = grp[0]
        il = (ys[4] - ys[0]) / 4.0
        row = np.nonzero((gray[int(ys[2]) - 1:int(ys[2]) + 2] < 140).any(axis=0))[0]
        xa = int(max(e.src_bbox[0] + e.src_bbox[2] for e in mine) + 0.4 * il)
        xb = int(min(bd[1], row.max() if len(row) else 0) - 0.2 * il)
        if xb - xa < 1.2 * il:
            continue
        ya, yb = int(ys[0] - 0.3 * il), int(ys[4] + 0.3 * il)
        reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
        wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.6 * il)), 1)))
        thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(2, int(0.28 * il)), 1), np.uint8))
        clean = cv2.morphologyEx(reg & ~(wide & ~thick & 1), cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
        n, _l, stt, _c = _ccs(clean, 8)
        found, other, low = [], False, 1.0
        for j in range(1, n):
            bx, by, bw, bh, ar = [int(v) for v in stt[j]]
            if ar < 0.15 * il * il or (bh >= 3.7 * il and bw <= 1.0 * il):      # 부스러기·끝 마디선
                continue
            ink = reg[by:by + bh, bx:bx + bw].astype(bool)
            sc = {}
            for base, ch in _REST_GLYPH.items():
                for f in (0.8, 0.9, 1.0, 1.1, 1.2):
                    t = brush._template(ch, 4 * il * f)
                    if t is not None and 0.6 <= t.shape[0] / max(1, bh) <= 1.6 and 0.6 <= t.shape[1] / max(1, bw) <= 1.6:
                        sc[base] = max(sc.get(base, 0.0), brush._iou_centered(ink, t))
            r = sorted(((v, k) for k, v in sc.items()), reverse=True)
            if r and r[0][0] >= 0.7 and (len(r) < 2 or r[0][0] - r[1][0] >= 0.1):
                found.append((xa + bx, ya + by, bw, bh, r[0][1]))
                low = min(low, r[0][0])
            elif bh >= 0.9 * il:
                other = True
        tot = s[1] + sum(4.0 / f[4] for f in found)
        if not found or other or (abs(tot / s[2] - round(tot / s[2])) > 1e-6 and not (last and low >= 0.75)):
            continue
        for gx, gy, bw, bh, base in found:
            el = Element(kind="rest", duration_base=base, dotted=False, src_bbox=(gx, gy, bw, bh), src_x=gx,
                         staff_no=1, voice_no=mine[0].voice_no)
            el.auto_added = True
            m.elements.append(el)
        out.append(f"{m.number}마디 {len(found)}개")
    return ["마디 끝에 찍혀 있는데 읽히지 않은 쉼표를 넣었습니다: " + ", ".join(out)] if out else []


def drop_backfilled_key(score, gray, staff_groups):
    """[v9.43] 곡 가운데 줄부터 찍힌 조표를 Audiveris가 앞줄까지 거슬러 적용한 것을 되돌린다(성가 467번: 앞 두 줄은 조표 없는
    가단조, 셋째 줄부터 ♯3개 — 앞줄의 도·파·솔이 모두 반음 올라가 나왔다). 첫 줄부터 이어지는 줄들에 음자리표는 읽혔는데 조표 자리가
    없고, 음자리표와 첫 음(박자표) 사이에 임시표 모양도 없으며, 그다음 줄부터 조표가 읽힌 때만. 반환: 알림 문구 목록."""
    from . import brush
    from score.model import _alter_map
    hx = getattr(score, "header_x", None) or {}
    ms = sorted(score.measures, key=lambda q: q.number)
    if gray is None or not ms or not score.fifths or ms[0].key_change is not None:
        return []
    H, W = gray.shape[:2]
    lines, first = [], {}
    for m in ms:
        if m.system not in first:
            first[m.system] = m
            lines.append(m.system)
    stop = None
    for ln in lines:
        m = first[ln]
        d_ = hx.get(ln) or {}
        if any(q.key_change is not None for q in ms if q.system == ln):
            return []
        if any(d.get("key") is not None for d in d_.values()):
            stop = ln
            break
        grp = (staff_groups or {}).get(ln) or []
        if not grp or not d_ or any(d.get("clef") is None for d in d_.values()):
            return []
        for sn, d in d_.items():
            if sn - 1 >= len(grp):
                return []
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            fx = [e.src_bbox[0] for e in m.elements if e.src_bbox and e.staff_no == sn]
            if not fx:
                return []
            xa, xb = int(d["clef"] + 1.2 * il), int(min(fx) - 0.1 * il)
            if d.get("time") is not None:
                xb = int(min(xb, d["time"] - 0.8 * il))
            ya, yb = int(max(0, ys[0] - 2.0 * il)), int(min(H, ys[4] + 1.0 * il))
            if xb - xa < 0.5 * il:
                continue
            reg = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
            wide = cv2.morphologyEx(reg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.45 * il)), 1)))
            thick = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((max(2, int(0.28 * il)), 1), np.uint8))
            n, _l, st, _c = _ccs(reg & ~(wide & ~thick & 1), 8)
            for j in range(1, n):
                bx, by, bw, bh = [int(v) for v in st[j][:4]]
                if bh >= 1.7 * il and 0.5 * il <= bw <= 1.6 * il and xb - xa >= 0.9 * il:
                    sc = brush.match_templates(reg[by:by + bh, bx:bx + bw].astype(bool), il)
                    if max(sc.get(k, 0.0) for k in ("sharp", "flat", "natural")) >= 0.6:
                        return []                          # 조표가 있는데 자리만 못 읽었다
    if stop is None or stop == lines[0]:
        return []
    f = score.fifths
    m1 = first[stop]
    score.fifths, m1.key_change = 0, f
    steps = {k for k, v in _alter_map(f).items() if v}
    for m in ms:
        if m.number >= m1.number:
            break
        seen = {}
        for e in sorted((q for q in m.elements if q.kind == "note"), key=lambda q: q.src_x):
            k = (e.staff_no, e.step, e.octave)
            if e.accidental:
                seen[k] = e.alter
            elif e.step in steps:
                e.alter = seen.get(k, 0)
    return [f"1~{m1.number - 1}마디에는 조표가 찍혀 있지 않아 {m1.number}마디부터 적용했습니다({'♯' if f > 0 else '♭'} {abs(f)}개)"]


def demote_key_to_accidental(score, staff_groups):
    """[v9.42] 줄 첫 음의 임시표를 Audiveris가 조표로 읽은 것을 되돌린다(성가 305번 12마디 시♭ → 앞 두 줄까지 ♭1 조표가 되어
    시가 모두 시♭으로 나오고 박자표가 밀렸다). 조표 하나짜리 구간에서, 조표 잉크가 있는 줄이 딱 한 줄뿐이고 그 기호가
    첫 음 바로 왼쪽(1.2칸 안)·같은 음이름이며, 앞이나 뒤 구간이 조표 없음일 때만. 반환: 알림 문구 목록."""
    hx = getattr(score, "header_x", None) or {}
    ms = sorted(score.measures, key=lambda q: q.number)
    if not ms:
        return []
    regs, f = [], score.fifths                             # [조표, 마디들]
    for m in ms:
        if m.key_change is not None and regs and m.key_change != f:
            f = m.key_change
            regs.append([f, [m]])
        elif regs:
            regs[-1][1].append(m)
        else:
            f = m.key_change if m.key_change is not None else f
            regs.append([f, [m]])
    out = []
    for i, (f, rm) in enumerate(regs):
        if abs(f) != 1:
            continue
        near = regs[i - 1][0] if i else (regs[i + 1][0] if len(regs) > 1 else 0)
        if near != 0:
            continue
        first = {}
        for m in rm:
            if m.first_in_system or m is ms[0]:
                first.setdefault(m.system, m)
        if len(first) < (1 if i else 2) or any(d.get("noclef") for ln in first for d in (hx.get(ln) or {}).values()):
            continue
        inked = [(ln, sn, d) for ln in first for sn, d in (hx.get(ln) or {}).items() if d.get("key") is not None]
        if len(inked) != 1 or (len(first) == 1 and rm[0] is not first[inked[0][0]]):
            continue
        ln, sn, d = inked[0]
        grp = (staff_groups or {}).get(ln) or []
        els = sorted((e for e in first[ln].elements if e.src_bbox and e.staff_no == sn and not e.is_grace),
                     key=lambda e: e.src_bbox[0])
        if not els or sn - 1 >= len(grp) or els[0].kind != "note" or els[0].step != ("F" if f > 0 else "B"):
            continue
        n0 = els[0]
        il = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
        right = d["key"] + (d.get("key_w") or il)
        if not -0.4 * il <= n0.src_bbox[0] - right <= 1.2 * il:
            continue
        kind, alt = ("sharp", 1) if f > 0 else ("flat", -1)
        n0.accidental, n0.alter = kind, alt
        n0.acc_recovered = True
        n0.acc_dx = float((d["key"] + right) / 2.0 - (n0.src_bbox[0] + n0.src_bbox[2] / 2.0))
        d.pop("key", None)
        d.pop("key_w", None)
        if i == 0:
            score.fifths = 0
        rm[0].key_change = None
        if i + 1 < len(regs) and regs[i + 1][0] == 0:
            regs[i + 1][1][0].key_change = None
        for m in rm:
            seen = {}
            for e in sorted((q for q in m.elements if q.kind == "note"), key=lambda q: q.src_x):
                k = (e.staff_no, e.step, e.octave)
                if e.accidental:
                    seen[k] = e.alter
                elif e.step == n0.step:
                    e.alter = seen.get(k, 0)
        out.append(f"{first[ln].number}마디 {n0.step}{'♯' if f > 0 else '♭'}")
    return ["조표로 읽힌 첫 음의 임시표를 임시표로 되돌렸습니다: " + ", ".join(out)] if out else []


def fix_flags_under_text(score, gray, staff_groups):
    """[v9.42] 기둥 끝에 코드 글자가 겹친 음의 꼬리 수 — 글자를 꼬리로 세어 4분이 8분, 8분이 16·32분이 된 것(성가 278번).
    같은 쪽의 깨끗한 8분음표들에서 꼬리 모양을 배워, 글자가 겹친 음에 그 모양이 실제로 찍혀 있는지 본다(글자가 가리지 않는
    아래쪽까지 덮여야 한다). 박자 있는 마디는 맞던 것을 깨지 않고, 고쳐서 맞을 때만. 반환: 알림 문구 목록."""
    from score import editing as ed
    if gray is None:
        return []
    H, W = gray.shape[:2]
    S = 20                                                 # 배운 모양의 한 칸 화소 수
    th, tw = int(2.9 * S), int(1.15 * S)

    def crop(sx, tip, up, il, dy=0.0, raw=False):
        y0 = tip + dy - 0.1 * il if up else tip - dy - 2.8 * il
        xa, xb, ya, yb = int(round(sx + 0.12 * il)), int(round(sx + 1.27 * il)), int(round(y0)), int(round(y0 + 2.9 * il))
        if xa < 0 or ya < 0 or xb >= W or yb >= H or xb - xa < 4:
            return None
        r = (gray[ya:yb, xa:xb] < 140).astype(np.uint8)
        if not raw:                                        # 오선(얇은 가로줄) 걷기
            r = cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((max(2, int(0.17 * il)), 1), np.uint8))
        r = cv2.resize(r, (tw, th), interpolation=cv2.INTER_NEAREST)
        return r if up else r[::-1]

    todo, learn, lens = [], {True: [], False: []}, {True: [], False: []}
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or e.duration_base < 4 or not e.src_bbox or not getattr(e, "src_stem", None) \
                    or e.staff_no - 1 >= len(grp) or getattr(e, "beam_group", -1) not in (-1, None):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            sx, y0, y1 = e.src_stem
            up = (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (y0 + y1) / 2.0
            tip = y0 if up else y1
            a, b = (tip - 1.0 * il, tip - 0.12 * il) if up else (tip + 0.12 * il, tip + 1.0 * il)
            out_ = gray[int(max(0, a)):int(max(0, b)), int(max(0, sx - 0.6 * il)):int(sx + 1.2 * il)] < 140
            rows = out_.any(axis=1).sum() if out_.size else 0
            on_text = rows > 0.35 * il
            if on_text or y1 - y0 > 4.3 * il or e.duration_base == 4:            # [v9.43] 꼬리를 놓쳐 4분으로 둔 음도(성가 476번 13마디)
                todo.append((m, e, il, sx, tip, up))
            elif e.duration_base == 8 and _flag_strokes(gray, e, il) == 1:
                c = crop(sx, tip, up, il)
                if c is not None:
                    learn[up].append(c)
                    lens[up].append((y1 - y0) / il)
    tmpl = {}
    for up in (True, False):
        if len(learn[up]) >= 4:
            t = np.mean(learn[up], axis=0) >= 0.7
            if t.sum() >= 0.35 * S * S:
                tmpl[up] = t
    per = {}
    for m, e, il, sx, tip, up in todo:
        t = tmpl.get(up)
        if t is None:
            continue
        L = abs(e.src_stem[2] - e.src_stem[1]) / il
        # 글자가 붙어 기둥이 길게 재졌을 수 있다 → 보통 길이까지 당겨 본다
        span = max(0.0, L - float(np.median(lens[up]))) + 0.35

        def cover(dy):
            c = crop(sx, tip, up, il, dy, raw=True)
            if c is None:
                return 0.0
            c = cv2.dilate(c, np.ones((3, 3), np.uint8))
            low = np.zeros_like(t)
            low[int(1.3 * S):] = t[int(1.3 * S):]          # 글자가 닿지 않는 아래쪽
            return min((c[t] > 0).mean(), (c[low] > 0).mean() if low.sum() >= 10 else 1.0)
        dys = np.arange(-0.2, span + 0.01, 0.1) * il
        best = max(((cover(d), d) for d in dys), default=(0, 0))
        if best[0] >= 0.85:
            second = max(cover(best[1] + s * il) for s in (0.6, 0.7, 0.8, 0.9, 1.0))
            base = 8 if second < 0.8 else None             # 꼬리 둘 이상이면 지금 값을 둔다
        elif best[0] <= 0.65:
            base = 4
        else:
            base = None
        if base == 8 and best[1] > 0.3 * il and e.duration_base == 8:
            # [v9.50] 기둥 끝에 코드 글자가 붙어 기둥을 길게 잰 것(성가 326번 59마디 C♯) — 꼬리가 꼭 맞은 자리로 줄인다
            s_ = list(e.src_stem)
            s_[1 if up else 2] += best[1] if up else -best[1]
            e.src_stem = tuple(s_)
        if e.duration_base == 4 and not _flag_touches(gray, e, il):
            continue                                       # [v9.60] 기둥 아래 늘임표를 꼬리로 본 것(봄이 오면 21마디)
        if e.duration_base == 4 and best[0] < 0.9:         # [v9.44] 점4분도(성가 259번 13마디: 꼬리에 mf가 겹침)
            continue
        if base is not None and base != e.duration_base:
            per.setdefault(m.number, (m, []))[1].append((e, base))
    if not per:
        return []
    good = ("ok", "anacrusis", "time_change")
    out = []
    known = getattr(score, "time_sig_known", True)
    for n in sorted(per):
        m, ch = per[n]
        free = getattr(m, "free_meter", False) or not known
        saved = []
        for e, b in ch:
            mem = [e] if getattr(e, "chord_group", -1) in (-1, None) else \
                [q for q in m.elements if q.chord_group == e.chord_group and q.staff_no == e.staff_no]
            for q in mem:
                saved.append((q, q.duration_base))
                q.duration_base = b
        if not free and (ed.validate(score).get(n) or ("",))[0] not in good:
            for q, b in reversed(saved):
                q.duration_base = b
            continue
        out.append(f"{n}마디({len(ch)})")
    return ["코드 글자를 꼬리로 세어 짧아진 음의 길이를 원본 꼬리 모양으로 바로잡았습니다: " + ", ".join(out)] if out else []


def _beam_between_tips(gray, a, b, il):
    """[v9.41] 기둥 끝에 글자가 붙어 끝을 너무 멀리 잰 쪽이 있으면 머리 쪽으로 2칸까지 당겨 가며 찾는다."""
    for da, db in [(0, 0)] + [p for k in range(1, 11) for p in ((0.2 * k, 0), (0, 0.2 * k))]:
        if _beam_line_ok(gray, a, b, il, da * il, db * il):
            return True
    return False


def _pair_beam_levels(gray, a, b, il):
    """[v9.43] 이웃한 두 음의 기둥 끝을 잇는 빔 줄 수(0 = 없음). 코드 글자가 겹쳐 한쪽 기둥 옆만 보면 헷갈리는 빔을 두 기둥 사이
    전체로 센다."""
    if not (getattr(a, "src_stem", None) and getattr(b, "src_stem", None) and a.src_bbox and b.src_bbox):
        return 0
    for da, db in [(0, 0)] + [p for k in range(1, 11) for p in ((0.2 * k, 0), (0, 0.2 * k))]:
        if _beam_line_ok(gray, a, b, il, da * il, db * il):
            lv = 1
            while lv < 3 and any(_beam_line_ok(gray, a, b, il, (da + s * lv) * il, (db + s * lv) * il) for s in (0.7, 0.8, 0.9)):
                lv += 1
            return lv
    return 0


def _paired_lengths(gray, seq, il):
    """[v9.43] 차례로 놓인 음(4분보다 짧을 수 있는 음)에서 빔으로 이어진 짝을 찾아 {id(음): 길이}."""
    out = {}
    for a, b in zip(seq, seq[1:]):
        if a.kind != "note" or b.kind != "note" or a.duration_base < 4 or b.duration_base < 4:
            continue
        lv = _pair_beam_levels(gray, a, b, il)
        if lv:
            for e in (a, b):
                hb_ = 1 if lv < 3 and _half_beam(gray, e, il, lv) else 0       # [v9.50] 반쪽 빔(점8분 뒤의 16분)
                out[id(e)] = max(out.get(id(e), 0), 4 * 2 ** (lv + hb_))
    return out


def _beam_line_ok(gray, a, b, il, da, db):
    """[v9.41] 두 기둥 끝을 잇는 곧은 굵은 띠가 처음부터 끝까지 있는가. 코드 글자가 겹친 열은 굵게 보여도 되지만 넷에 하나까지."""
    H, W = gray.shape[:2]
    tips = []
    for e in (a, b):
        sx, y0, y1 = e.src_stem
        up = (e.src_bbox[1] + e.src_bbox[3] / 2.0) > (y0 + y1) / 2.0
        tips.append((sx, y0 if up else y1, up))
    (xa, ta, ua), (xb, tb, ub) = tips
    ta, tb = ta + (da if ua else -da), tb + (db if ub else -db)
    if ua != ub or xb - xa < 0.9 * il or abs(tb - ta) > 0.6 * (xb - xa):
        return False
    s = 1 if ua else -1
    n, clean, miss = 0, 0, 0
    for f in np.linspace(0.08, 0.92, 15):
        x = int(round(xa + (xb - xa) * f))
        yc = ta + (tb - ta) * f + s * 0.25 * il
        ya_, yb_ = int(max(0, yc - 0.9 * il)), int(min(H, yc + 0.9 * il))
        if not (1 <= x < W - 1) or yb_ - ya_ < 3:
            return False
        col = (gray[ya_:yb_, x - 1:x + 2] < 140).all(axis=1)
        c = int(round(yc - ya_))
        runs, st = [], None
        for i, v in enumerate(list(col) + [False]):
            if v and st is None:
                st = i
            elif not v and st is not None:
                runs.append((st, i))
                st = None
        r = [q for q in runs if q[0] - 0.3 * il <= c <= q[1] + 0.3 * il and q[1] - q[0] >= 0.28 * il]
        n += 1
        if not r:
            miss += 1
        elif any(q[1] - q[0] <= 0.85 * il for q in r):
            clean += 1
    return miss == 0 and clean >= 0.7 * n


def _snap_tips_to_beam(gray, a, b, il):
    """[v9.43] 두 기둥 끝을 원본 빔의 바깥 가장자리에 맞춘다 — 되살린 음·글자가 겹친 음은 기둥 끝을 0.3칸쯤 어긋나게 재어
    빔이 원본보다 안쪽에 그려졌다. 글자가 겹치지 않은 열(굵기 0.28~0.75칸)로 직선을 맞춘다."""
    H, W = gray.shape[:2]
    up = (a.src_bbox[1] + a.src_bbox[3] / 2.0) > (a.src_stem[1] + a.src_stem[2]) / 2.0
    i = 1 if up else 2
    xa, xb, ta, tb = a.src_stem[0], b.src_stem[0], a.src_stem[i], b.src_stem[i]
    px, py = [], []
    for f in np.linspace(0.08, 0.92, 21):
        x = int(round(xa + (xb - xa) * f))
        yc = ta + (tb - ta) * f + (0.4 if up else -0.4) * il
        y0, y1 = int(max(0, yc - 1.3 * il)), int(min(H, yc + 1.3 * il))
        if not 1 <= x < W - 1 or y1 - y0 < 5:
            return
        col = (gray[y0:y1, x - 1:x + 2] < 140).all(axis=1)
        runs, st = [], None
        for k, v in enumerate(list(col) + [False]):
            if v and st is None:
                st = k
            elif not v and st is not None:
                if 0.28 * il <= k - st <= 0.75 * il:
                    runs.append((st, k))
                st = None
        if runs:
            r = min(runs, key=lambda q: abs((q[0] + q[1]) / 2.0 + y0 - yc))
            px.append(x)
            py.append(y0 + (r[0] if up else r[1]))
    if len(px) < 8:
        return
    px, py = np.array(px, float), np.array(py, float)
    for _k in range(3):
        k_, c_ = np.polyfit(px, py, 1)
        d = np.abs(py - (k_ * px + c_))
        keep = d <= max(1.5, 0.08 * il)
        if keep.all():
            break
        if keep.sum() < 7:
            return
        px, py = px[keep], py[keep]
    for e in (a, b):
        t = float(k_ * e.src_stem[0] + c_)
        if abs(t - e.src_stem[i]) <= 1.6 * il:
            s = list(e.src_stem)
            s[i] = t
            e.src_stem = tuple(s)
    if abs(a.src_stem[i] - (k_ * a.src_stem[0] + c_)) < 1 and abs(b.src_stem[i] - (k_ * b.src_stem[0] + c_)) < 1:
        h_ = 0.46 * il                                     # 빔 가운데 선(그리기는 여기서 반 두께 바깥을 가장자리로 쓴다)
        off = h_ / 2.0 if up else -h_ / 2.0
        bm = (float(a.src_stem[0]), float(a.src_stem[i] + off), float(b.src_stem[0]), float(b.src_stem[i] + off), float(h_))
        if a.duration_base == b.duration_base == 8:
            for e in (a, b):
                e.src_beams = (list(getattr(e, "src_beams", None) or []) if e is a else []) + [bm]


def _beam_arrives(gray, a, b, il):
    """[v9.71] 뒤 음의 기둥 바로 왼쪽(0.2~0.5칸)에 기둥 끝 높이의 두꺼운 띠가 닿아 있는가 — 나란한 꼬리 둘은 여기가 비어 있다."""
    if not getattr(b, "src_stem", None) or not b.src_bbox:
        return False
    H, W = gray.shape[:2]
    sx, y0, y1 = b.src_stem
    up = (b.src_bbox[1] + b.src_bbox[3] / 2.0) > (y0 + y1) / 2.0
    # 코드 글자가 붙어 기둥 끝이 길게 재졌을 수 있어 머리 쪽으로 넉넉히 본다
    ya, yb = (int(y0 - 0.5 * il), int(min(y0 + 2.6 * il, b.src_bbox[1] - 0.6 * il))) if up else \
        (int(max(y1 - 2.6 * il, b.src_bbox[1] + b.src_bbox[3] + 0.6 * il)), int(y1 + 0.5 * il))
    ya, yb, xa, xb = max(0, ya), min(H, yb), int(max(0, sx - 0.5 * il)), int(sx - 0.2 * il)
    if yb - ya < 3 or xb - xa < 1:
        return False
    run = 0
    for v in (gray[ya:yb, xa:xb] < 140).all(axis=1):
        run = run + 1 if v else 0
        if run >= 0.28 * il:
            return True
    return False


def link_unbeamed_pairs(score, gray, staff_groups):
    """[v9.41] 길이는 8분·16분으로 맞게 되살렸지만 빔 묶음이 없어 꼬리로 그리던 이웃 음 — 원본에 기둥 끝을 잇는 빔이 있으면 묶는다
    (성가 292번 6마디: 빔 왼쪽 끝에 코드 'Am/C'의 C가 겹쳐 Audiveris가 빔을 놓쳤다)."""
    if gray is None:
        return []
    nxt = max([e.beam_group for m in score.measures for e in m.elements
               if getattr(e, "beam_group", None) is not None] + [0]) + 1
    out = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        rows = {}
        for e in m.elements:
            if e.src_bbox and not e.is_grace and e.staff_no - 1 < len(grp):
                rows.setdefault((e.staff_no, e.voice_no), {}).setdefault(
                    e.chord_group if getattr(e, "chord_group", -1) not in (-1, None) else -2 - id(e), []).append(e)
        for (sn, _v), slots in rows.items():
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            seq = sorted(slots.values(), key=lambda g: min(q.src_bbox[0] for q in g))
            for ga, gb in zip(seq, seq[1:]):
                for q in ga + gb:                          # [v9.43] 되살린 음은 기둥 정보가 없다(성가 417번 13마디)
                    if q.kind == "note" and q.duration_base >= 8 and not getattr(q, "src_stem", None):
                        q.src_stem = _find_stem(gray, q.src_bbox, il)
                a = next((q for q in ga if q.kind == "note" and getattr(q, "src_stem", None)), None)
                b = next((q for q in gb if q.kind == "note" and getattr(q, "src_stem", None)), None)
                if a is not None and b is not None and getattr(m, "free_meter", False) and len(ga) == len(gb) == 1 \
                        and {a.duration_base, b.duration_base} == {8, 16} and not a.dotted and not b.dotted \
                        and _pair_beam_levels(gray, a, b, il) == 1 and not any(
                            q[0].beam_group == a.beam_group and q[0] is not a and q[0] is not b
                            for q in seq if a.beam_group not in (-1, None) and q[0].kind == "note"):
                    a.duration_base = b.duration_base = 8  # 박자 없는 마디: 글자를 둘째 빔으로 센 것(성가 223번)
                    a.src_beams = b.src_beams = None
                    _snap_tips_to_beam(gray, a, b, il)
                if a is None or b is None or a.duration_base < 8 or b.duration_base < 8 \
                        or b.beam_group not in (-1, None) or not _beam_between_tips(gray, a, b, il):
                    continue
                if all(getattr(q, "beam_group", -1) in (-1, None) and not _beam_at_stem(gray, q, il)
                       and _flag_strokes(gray, q, il) == {8: 1, 16: 2, 32: 3}.get(q.duration_base) for q in (a, b)) \
                        and not _beam_arrives(gray, a, b, il):
                    continue                               # [v9.71] 둘 다 제 꼬리가 또렷하다 — 나란한 꼬리를 빔으로 본 것
                g = a.beam_group
                if g in (-1, None):
                    g, nxt = nxt, nxt + 1
                for q in ga + gb:
                    q.beam_group = g
                if len(ga) == len(gb) == 1:
                    _snap_tips_to_beam(gray, a, b, il)
                if m.number not in out:
                    out.append(m.number)
    # [v9.71] 거꾸로, 둘을 빔으로 묶어 두었지만 둘 다 제 꼬리가 또렷하고 사이에 빔이 없으면 푼다(상록수류 10마디)
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        by = {}
        for e in m.elements:
            if e.kind == "note" and e.beam_group not in (-1, None):
                by.setdefault((e.staff_no, e.beam_group), []).append(e)
        for (sn, _g), g in by.items():
            if len(g) != 2 or sn - 1 >= len(grp) or any(e.is_grace or not e.src_bbox or not getattr(e, "src_stem", None)
                                                        or e.chord_group not in (-1, None) for e in g):
                continue
            il = (grp[sn - 1][4] - grp[sn - 1][0]) / 4.0
            g.sort(key=lambda q: q.src_stem[0])
            if all(not _beam_at_stem(gray, q, il) and _flag_strokes(gray, q, il) == {8: 1, 16: 2, 32: 3}.get(q.duration_base) for q in g) \
                    and not _beam_arrives(gray, g[0], g[1], il):
                for q in g:
                    q.beam_group, q.src_beams = -1, None
    return ["Audiveris가 놓친 빔을 원본에서 찾아 묶었습니다: " + ", ".join(f"{n}마디" for n in out)] if out else []


def fix_overcounted_beams(score, gray, staff_groups):
    """[v8.25] 굵고 기울어진 8분 빔 하나를 Audiveris가 16분 겹빔으로 읽어 박이 모자란 마디(성가 204 주의 성심 홀로 8마디:
    G·F♯ 8분 둘을 16분으로). 박이 모자란 마디에서, 빔 묶음의 모든 16분음표 기둥 끝에 빔이 한 줄만 보이면 그 묶음을 8분으로
    바꿔 보고 마디가 맞을 때만 둔다. 반환: 알림 문구 목록."""
    from score import editing as ed
    if gray is None:
        return []
    out = []
    for m in score.measures:
        cap = ed._capacity_of(score, m)
        if ed.measure_status(m, cap) != "under":
            continue
        grp = (staff_groups or {}).get(m.system) or []
        groups = {}
        for e in m.elements:
            if e.kind == "note" and not e.is_grace and getattr(e, "beam_group", -1) not in (-1, None):
                groups.setdefault((e.staff_no, e.voice_no, e.beam_group), []).append(e)
        cands = []
        for (sn, v, bg), mem in groups.items():
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            six = [e for e in mem if e.duration_base == 16 and not e.in_triplet and not e.dotted]
            if len(six) < 2 or len(six) != len([e for e in mem if e.duration_base >= 16]):
                continue
            if all(_beam_levels_between(gray, a, b, il) == 1 for a, b in zip(six, six[1:])):
                cands.append(six)
        for six in cands:
            for e in six:
                e.duration_base = 8
            if ed.measure_status(m, cap) in ("ok", "anacrusis", "time_change"):
                out.append(f"{m.number}마디 16분→8분(빔이 한 줄)")
                break
            for e in six:
                e.duration_base = 16
    return out


def recover_triplets_multi(score, gray, staff_groups):
    """[v8.22] 한 마디에 셋잇단 묶음이 여럿이고 숫자 3이 오선 아래(또는 위)에 있는데 Audiveris가 하나도 읽지 못해
    박이 넘치는 마디(노래로 배우는 음악사 118마디: 아래 성부 8분 셋잇단 셋). 성부마다 같은 길이로 이어진 세 음 묶음
    아래·위에서 숫자 3을 찾아 찾은 묶음을 모두 셋잇단으로 하고, 마디가 맞을 때만 둔다. 반환: 알림 문구 목록."""
    from . import brush
    from score import editing as ed
    if gray is None:
        return []
    H, W = gray.shape[:2]
    out = []
    for m in score.measures:
        cap = ed._capacity_of(score, m)
        if ed.measure_status(m, cap) != "over":
            continue
        grp = (staff_groups or {}).get(m.system) or []
        changed = []
        for sn in sorted({e.staff_no for e in m.elements}):
            if sn - 1 >= len(grp):
                continue
            ys = grp[sn - 1]
            il = (ys[4] - ys[0]) / 4.0
            for v in sorted({e.voice_no for e in m.elements if e.staff_no == sn}):
                slots = {}
                for e in m.elements:
                    if e.staff_no == sn and e.voice_no == v and not e.is_grace and e.src_bbox:
                        k = e.chord_group if (e.kind == "note" and e.chord_group not in (-1, None)) else id(e)
                        slots.setdefault(k, []).append(e)
                seq = sorted(slots.values(), key=lambda g: min(q.src_bbox[0] for q in g))
                i = 0
                while i + 3 <= len(seq):
                    run = seq[i:i + 3]
                    heads = [g[0] for g in run]
                    if any(q.in_triplet or q.kind != "note" for q in heads) or len({(q.duration_base, q.dotted) for q in heads}) != 1:
                        i += 1
                        continue
                    xa = int(max(0, min(q.src_bbox[0] for g in run for q in g) - 0.5 * il))
                    xb = int(min(W, max(q.src_bbox[0] + q.src_bbox[2] for g in run for q in g) + 0.5 * il))
                    lo = max(q.src_bbox[1] + q.src_bbox[3] for g in run for q in g)
                    hi = min(q.src_bbox[1] for g in run for q in g)
                    hit = None
                    for ya, yb in ((max(ys[4], lo) + 0.1 * il, max(ys[4], lo) + 4.5 * il),
                                   (min(ys[0], hi) - 4.5 * il, min(ys[0], hi) - 0.1 * il)):
                        ya, yb = int(max(0, ya)), int(min(H, yb))
                        if yb - ya < il:
                            continue
                        h_ = brush.find_tuplet3(gray[ya:yb, xa:xb] < 140, il)
                        if h_ and h_[0] >= 0.6 and (hit is None or h_[0] > hit[0]):
                            hit = h_
                    if hit is None:
                        i += 1
                        continue
                    for g in run:
                        for q in g:
                            q.in_triplet, q.tup_actual, q.tup_normal = True, 3, 2
                            changed.append(q)
                    i += 3
        if not changed:
            continue
        if ed.measure_status(m, cap) == "ok":
            out.append(f"{m.number}마디")
        else:
            for q in changed:
                q.in_triplet = False
    # 둘째: 같은 성부에 셋잇단 묶음이 있고 바로 앞·뒤에 같은 길이 세 음이 셋잇단이 아니면(숫자 3이 빔·덧줄에 묻혀
    # 못 찾음) 그것도 셋잇단으로 — 마디가 맞을 때만(118마디 첫 묶음)
    # (먼저 이미 음표로 읽힌 머리 자리의 '읽지 못한 머리' 표시를 지운다 — 화음 나누기로 따로 선 음이 그대로 세어져
    #  짧은 성부를 '생략 쉼표'가 아니라 '누락'으로 봤다)
    for b in getattr(score, "ink_blobs", None) or []:
        if b.get("kind") != "head" or b.get("measure") is None:
            continue
        x0, y0, x1, y1 = b["box"]
        il_ = b.get("il") or 20.0
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        mm = next((q for q in score.measures if q.number == b["measure"]), None)
        if mm is not None and any(e.kind == "note" and e.src_bbox and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx) < 0.6 * il_
                                  and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cy) < 0.6 * il_ for e in mm.elements):
            b["kind"] = "used"
    refresh_unexplained(score)
    for m in score.measures:
        cap = ed._capacity_of(score, m)
        if ed.measure_status(m, cap) == "ok":
            continue
        for key in sorted({(e.staff_no, e.voice_no) for e in m.elements}):
            slots = {}
            for e in m.elements:
                if (e.staff_no, e.voice_no) == key and not e.is_grace and e.src_bbox:
                    k = e.chord_group if (e.kind == "note" and e.chord_group not in (-1, None)) else id(e)
                    slots.setdefault(k, []).append(e)
            seq = sorted(slots.values(), key=lambda g: min(q.src_bbox[0] for q in g))
            trip = [i for i, g in enumerate(seq) if g[0].in_triplet]
            if not trip:
                base = None
            else:
                base = (seq[trip[0]][0].duration_base, seq[trip[0]][0].dotted)
            if base is None:
                continue
            for start in (trip[0] - 3, trip[-1] + 1):
                run = seq[start:start + 3] if start >= 0 else []
                if len(run) != 3 or any(g[0].in_triplet or g[0].kind != "note"
                                        or (g[0].duration_base, g[0].dotted) != base for g in run):
                    continue
                for g in run:
                    for q in g:
                        q.in_triplet, q.tup_actual, q.tup_normal = True, 3, 2
                if ed.measure_status(m, cap) == "ok":
                    out.append(f"{m.number}마디(이어진 묶음)")
                    break
                for g in run:
                    for q in g:
                        q.in_triplet = False
    return ["오선 아래·위의 숫자 3으로 셋잇단 묶음을 찾아 넣었습니다: " + ", ".join(out)] if out else []


def _corner_fill(gray, box, il):
    """[v8.22] 머리 상자에서 마름모 바깥(네 귀퉁이 삼각형) 잉크 비율 — 마름모 ≈ 0, 타원 ≈ 0.5 이상(빈 타원도 테두리가 걸림).
    오선·기둥은 빼고 잰다. 잴 수 없으면 None."""
    H, W = gray.shape[:2]
    x, y, w, h = (int(round(v)) for v in box)
    if w < 6 or h < 6 or x < 0 or y < 0 or x + w > W or y + h > H:
        return None
    reg = gray[y:y + h, x:x + w] < 140
    wide = gray[y:y + h, max(0, x - int(il)):min(W, x + w + int(il))] < 140
    lines = wide.mean(axis=1) > 0.85                  # 오선·덧줄 행
    reg = reg.copy()
    reg[lines, :] = False
    cols = reg.mean(axis=0) > 0.9                     # 기둥 열
    reg[:, cols] = False
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    outside = (np.abs(xx - cx) / (w / 2.0) + np.abs(yy - cy) / (h / 2.0)) > 1.15
    outside &= ~lines[:, None]
    outside &= ~cols[None, :]
    if outside.sum() < 8:
        return None
    return float(reg[outside].mean())


def refine_diamond_heads(score, gray, staff_groups):
    """[v8.22] 마름모 머리 표시를 원본 모양으로 다시 확인한다.
    ① 마름모로 표시된 음인데 원본 머리 네 귀퉁이에 잉크가 있으면(타원) 마름모를 뗀다 — 화음·묶음 번호로 번져 보통 타원
       음까지 마름모로 그려졌다(노래로 배우는 음악사).
    ② 같은 성부에서 바로 앞뒤 음(2.5칸 안)이 마름모인데 이 음만 아니고 귀퉁이가 비어 있으면 마름모를 붙인다
       (118마디 셋잇단 가운데 음 — 빔에 걸려 마름모 찾기에서 빠짐). 반환 (뗀 수, 붙인 수)."""
    if gray is None:
        return 0, 0
    off = on = 0
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        notes = sorted((e for e in m.elements if e.kind == "note" and e.src_bbox and not e.is_grace),
                       key=lambda e: e.src_bbox[0])
        if not any(getattr(e, "head", "") == "diamond" for e in notes):
            continue
        for e in notes:
            if e.staff_no - 1 >= len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            cf = _corner_fill(gray, e.src_bbox, il)
            if cf is None:
                continue
            if getattr(e, "head", "") == "diamond":
                if cf > 0.35:
                    e.head = ""
                    off += 1
            elif getattr(e, "head", "") == "" and cf < 0.15:
                nb = [q for q in notes if q is not e and q.voice_no == e.voice_no and q.staff_no == e.staff_no
                      and abs(q.src_bbox[0] - e.src_bbox[0]) < 2.5 * il]
                if nb and all(getattr(q, "head", "") == "diamond" for q in nb):
                    e.head = "diamond"
                    on += 1
    return off, on
