# omr_bridge/brush.py
# ---------------------------------------------------------------------------
# [v2.60 붓으로 기호 넣기] 사용자가 원본 위에 붓으로 칠한 영역 안의 잉크를 읽어 어떤 기호인지 판단한다.
# 두 번 클릭(점 하나)으로는 '어디까지가 그 기호인지' 알 수 없던 작은 이음줄·쐐기 등을, 사용자가 범위를
# 정해 주므로 확실히 읽을 수 있다. 결과는 가능성 순 후보 목록 — 사용자가 하나를 골라 마무리한다.
#
# 후보 키(내부 값 — 화면 문구와 분리): slur, tie, cresc, decresc, staccato, tenuto, dot
# 좌표: 페이지 그림 좌표(인식 좌표, 곡 좌표 - 페이지 dy).
# ---------------------------------------------------------------------------
import cv2
import numpy as np


def _ccs(img, conn=8, *a, **k):
    """[v6.30] 빈 그림이면 cv2가 죽으므로 '덩어리 없음'을 돌려준다."""
    import numpy as _np, cv2 as _cv2
    if img is None or img.size == 0 or img.shape[0] < 1 or img.shape[1] < 1:
        return 1, _np.zeros((0, 0), _np.int32), _np.zeros((1, 5), _np.int32), _np.zeros((1, 2), _np.float64)
    return _cv2.connectedComponentsWithStats(_np.ascontiguousarray(img), conn, *a, **k)


KINDS = ("slur", "tie", "cresc", "decresc", "staccato", "tenuto", "dot")

# [v2.70] 악보 글꼴(SMuFL·Bravura) 모양과 비교해 고르는 기호들: 내부 키 → 글리프(위·아래 변형)
TEMPLATES = {
    "accent": ("\uE4A0", "\uE4A1"), "marcato": ("\uE4AC", "\uE4AD"),
    "staccatissimo": ("\uE4A6", "\uE4A7"), "fermata": ("\uE4C0", "\uE4C1"),
    "sharp": ("\uE262",), "flat": ("\uE260",), "natural": ("\uE261",),
    "dyn:ppp": ("\uE52A",), "dyn:pp": ("\uE52B",), "dyn:p": ("\uE520",), "dyn:mp": ("\uE52C",),
    "dyn:mf": ("\uE52D",), "dyn:f": ("\uE522",), "dyn:ff": ("\uE52F",), "dyn:fff": ("\uE530",),
    "dyn:fp": ("\uE534",), "dyn:sfz": ("\uE539",),
    # [v2.80] 꾸밈·숨표·이동·옥타브·페달
    "trill": ("\uE566",), "mordent": ("\uE56C",), "turn": ("\uE567",), "breath": ("\uE4CE",),
    "segno": ("\uE047",), "coda": ("\uE048",), "ped": ("\uE650",), "ped_up": ("\uE655",),
    # [v2.90] 트레몰로(기둥 빗금 1~3개)·카이주라(//)
    "tremolo1": ("\uE220",), "tremolo2": ("\uE221",), "tremolo3": ("\uE222",), "caesura": ("\uE4D1",),
    # [v7.00] 쉼표(4분·8분·16분) — 칠한 자리의 쉼표를 그 마디에 넣는다
    "rest:4": ("\uE4E5",), "rest:8": ("\uE4E6",), "rest:16": ("\uE4E7",),
}
# [v2.80] 옥타브 기호는 칠한 범위 왼쪽의 글자 부분으로 비교(오른쪽은 점선)
OTTAVA = {"8va": "\uE511", "8vb": "\uE51C", "15ma": "\uE514"}
# [v2.80] 글자로 쓰는 이동 기호
TEXTS = {"dc": "D.C.", "ds": "D.S.", "fine": "Fine", "dc_al_fine": "D.C. al Fine", "dc_al_coda": "D.C. al Coda",
         "ds_al_fine": "D.S. al Fine", "ds_al_coda": "D.S. al Coda", "to_coda": "To Coda",
         # [v2.90] 글자 셈여림(점점 세게·여리게)
         "cresc_text": "cresc.", "dim_text": "dim.", "decresc_text": "decresc."}
_TXCACHE = {}
_TXCOUNT = {}
# [v3.40] 박자표: C·₵ 기호와 자주 쓰는 숫자 박자표(위·아래 숫자를 오선 2·4번째 칸 가운데에 쌓은 모양)
TIMESIGS = {"ts:common": None, "ts:cut": None, "ts:2/4": (2, 4), "ts:3/4": (3, 4), "ts:4/4": (4, 4),
            "ts:2/2": (2, 2), "ts:3/8": (3, 8), "ts:6/8": (6, 8), "ts:9/8": (9, 8), "ts:12/8": (12, 8),
            "ts:5/4": (5, 4), "ts:3/2": (3, 2),
            # [v8.20] 곡 가운데 바뀜에 자주 나오는 박자(첫눈 오는 날 만나자 6/4 — 없어서 3/4로 읽음)
            "ts:6/4": (6, 4), "ts:7/4": (7, 4), "ts:9/4": (9, 4), "ts:12/4": (12, 4), "ts:2/8": (2, 8),
            "ts:4/8": (4, 8), "ts:5/8": (5, 8), "ts:7/8": (7, 8), "ts:4/2": (4, 2), "ts:6/2": (6, 2),
            "ts:6/16": (6, 16), "ts:12/16": (12, 16)}
_TS_GLYPH = {"ts:common": "\uE08A", "ts:cut": "\uE08B"}
TUPLET3 = "\uE883"                     # 잇단음표 숫자 3(글꼴의 기울어진 숫자)
_TSCACHE = {}


def _timesig_template(key, il):
    """박자표 모양(부울): C·₵는 글리프 하나, 숫자는 위(2번째 칸 가운데)·아래(4번째 칸 가운데)에 쌓는다."""
    ck = (key, int(il))
    if ck in _TSCACHE:
        return _TSCACHE[ck]
    from PIL import Image, ImageDraw
    from score import smufl
    size = int(4 * il)
    fnt = smufl.get_match_font(size)
    im = Image.new("L", (size * 3, size * 3), 0)
    d = ImageDraw.Draw(im)
    top = size                                          # 오선 맨 윗줄 y
    if key in _TS_GLYPH:
        d.text((size * 1.5, top + 2 * il), _TS_GLYPH[key], font=fnt, fill=255, anchor="mm")
    else:
        b, bt = TIMESIGS[key]
        digs = smufl.GLYPHS["timeSig"]
        d.text((size * 1.5, top + 1 * il), "".join(digs[c] for c in str(b)), font=fnt, fill=255, anchor="mm")
        d.text((size * 1.5, top + 3 * il), "".join(digs[c] for c in str(bt)), font=fnt, fill=255, anchor="mm")
    a = np.array(im) > 110
    ys, xs = np.nonzero(a)
    out = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else None
    _TSCACHE[ck] = out
    return out


def _digits_template(text, il):
    ck = ("dg", text, int(il))
    if ck in _TSCACHE:
        return _TSCACHE[ck]
    from PIL import Image, ImageDraw
    from score import smufl
    size = int(4 * il)
    im = Image.new("L", (size * 3, size * 2), 0)
    digs = smufl.GLYPHS["timeSig"]
    ImageDraw.Draw(im).text((size * 1.5, size), "".join(digs[c] for c in text), font=smufl.get_match_font(size),
                            fill=255, anchor="mm")
    a = np.array(im) > 110
    ys, xs = np.nonzero(a)
    out = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else None
    _TSCACHE[ck] = out
    return out


def _trim(a):
    ys, xs = np.nonzero(a)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else None


def match_timesigs(ink, il):
    """칠한 잉크(오선을 지우고 세로로 이은 것)와 박자표 모양 비교 {키: 겹침}. 박자표는 오선 높이의 절반 이상.
    숫자 박자표는 위·아래 숫자를 따로 비교한다(3/4와 5/4·2/4가 통째로는 비슷하게 겹친다)."""
    out = {}
    if ink is None or ink.shape[0] < 1.5 * il or ink.shape[0] > 5.0 * il or ink.shape[1] > 4.5 * il:
        return out
    # 위·아래 숫자 나누기: 가운데 근처의 빈 줄(없으면 한가운데)
    H = ink.shape[0]
    rows = ink.any(axis=1)
    mids = [r for r in range(int(H * 0.3), int(H * 0.7)) if not rows[r]]
    cut = min(mids, key=lambda r: abs(r - H / 2)) if mids else H // 2
    top_, bot_ = _trim(ink[:cut]), _trim(ink[cut:])
    two = top_ is not None and bot_ is not None and top_.shape[0] >= 0.8 * il and bot_.shape[0] >= 0.8 * il
    for k in TIMESIGS:
        best = 0.0
        if k in _TS_GLYPH or not two:
            for f in (0.85, 0.95, 1.05, 1.15):
                t = _timesig_template(k, il * f)
                if t is None or not (0.7 <= t.shape[0] / max(1, ink.shape[0]) <= 1.45):
                    continue
                best = max(best, _iou_centered(ink, t))
            if k not in _TS_GLYPH:
                best *= 0.85                      # 위·아래로 나뉘지 않은 잉크는 숫자 박자표일 가능성이 낮다
        else:
            b, bt = TIMESIGS[k]
            for f in (0.85, 0.95, 1.05, 1.15):
                tt, tb = _digits_template(str(b), il * f), _digits_template(str(bt), il * f)
                if tt is None or tb is None or not (0.7 <= tt.shape[0] / max(1, top_.shape[0]) <= 1.45):
                    continue
                best = max(best, min(_iou_centered(top_, tt), _iou_centered(bot_, tb)))
        out[k] = best
    return out


def find_tuplet3(ink, il):
    """잇단음표 '3' 찾기: 잉크 조각 중 글꼴의 기울어진 숫자 3과 가장 닮은 것.
    반환 (겹침, 숫자 가운데 x, 가운데 y, 괄호 있음?) — 좌표는 ink 안 좌표. 없으면 None.
    괄호: 숫자 양쪽으로 뻗은 가로선(폭의 절반 이상)."""
    if ink is None or ink.sum() < 6:
        return None
    n, lab, st, _c = _ccs(ink.astype(np.uint8), 8)
    best = None
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if not (0.6 * il <= h <= 2.4 * il and 0.4 * il <= w <= 1.8 * il and a >= 10):
            continue
        comp = (lab[y:y + h, x:x + w] == j)
        for f in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3):
            t = _template(TUPLET3, 4 * il * f)
            if t is None or not (0.75 <= t.shape[0] / max(1, h) <= 1.33):
                continue
            v = _iou_centered(comp, t)
            if best is None or v > best[0]:
                best = (v, x + w / 2.0, y + h / 2.0, (x, y, w, h))
    if best is None:
        return None
    v, dcx, dcy, (x, y, w, h) = best
    rest = ink.copy()
    rest[:, x:x + w] = 0
    cols = rest.any(axis=0)
    left, right = cols[:x].sum(), cols[x + w:].sum()
    bracket = left >= 1.0 * il and right >= 1.0 * il
    return v, dcx, dcy, bracket


def _text_template(text):
    if text in _TXCACHE:
        return _TXCACHE[text]
    from PIL import Image, ImageDraw
    from score.render import _font_header
    fnt = _font_header(60)
    im = Image.new("L", (60 * (len(text) + 2), 140), 0)
    ImageDraw.Draw(im).text((20, 100), text, font=fnt, fill=255, anchor="ls")
    a = np.array(im) > 110
    ys, xs = np.nonzero(a)
    out = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    _TXCACHE[text] = out
    return out


def match_texts(ink, il=20.0):
    """글자 이동 기호: 글자 그림을 잉크 상자 크기로 맞춰 겹침(가로세로 비가 크게 다르면 0).
    [v2.90] 글자는 높이가 있고(0.55칸 이상) 조각이 여럿이다 — 납작한 선(테누토 등)을 글자로 늘려 맞추지 않게."""
    out = {}
    if ink is None or ink.shape[1] < 8 or ink.shape[0] < 0.55 * il:
        return out
    n_, _l, st_, _c = _ccs(ink.astype(np.uint8), 8)
    n_ink = sum(1 for j in range(1, n_) if st_[j][4] >= 4)
    if n_ink < 2:
        return out
    ar = ink.shape[1] / float(max(1, ink.shape[0]))
    for k, t in TEXTS.items():
        tt = _text_template(t)
        tar = tt.shape[1] / float(tt.shape[0])
        if not (0.65 <= ar / tar <= 1.5):
            out[k] = 0.0
            continue
        tr = cv2.resize(tt.astype(np.uint8), (ink.shape[1], ink.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        out[k] = _iou_centered(ink, tr)
    return out
_TCACHE = {}


def _template(ch, size):
    """글리프 하나를 그 크기로 그려 잉크 부분만(부울 배열)."""
    key = (ch, int(size))
    if key in _TCACHE:
        return _TCACHE[key]
    from PIL import Image, ImageDraw
    from score import smufl
    fnt = smufl.get_match_font(int(size))
    im = Image.new("L", (int(size * 3), int(size * 3)), 0)
    ImageDraw.Draw(im).text((size, size * 1.6), ch, font=fnt, fill=255, anchor="ls")
    a = np.array(im) > 110
    ys, xs = np.nonzero(a)
    out = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else None
    _TCACHE[key] = out
    return out


def _iou_centered(a, b):
    """두 부울 그림을 가운데를 맞춰 겹친 IoU(1px 번짐 허용)."""
    H = max(a.shape[0], b.shape[0]) + 4
    W = max(a.shape[1], b.shape[1]) + 4
    A = np.zeros((H, W), np.uint8)
    B = np.zeros((H, W), np.uint8)
    ya, xa = (H - a.shape[0]) // 2, (W - a.shape[1]) // 2
    yb, xb = (H - b.shape[0]) // 2, (W - b.shape[1]) // 2
    A[ya:ya + a.shape[0], xa:xa + a.shape[1]] = a
    B[yb:yb + b.shape[0], xb:xb + b.shape[1]] = b
    k = np.ones((3, 3), np.uint8)
    Ad, Bd = cv2.dilate(A, k), cv2.dilate(B, k)
    inter = (A & Bd).sum() + (B & Ad).sum()
    return inter / float(max(1, A.sum() + B.sum()))


def match_templates(ink, il):
    """잉크(부울, 기호 하나를 감싸게 자른 것)와 글꼴 모양을 크기 여러 단계로 맞춰 {키: 점수}."""
    if ink is None or ink.sum() < 6:
        return {}
    out = {}
    for key, chars in TEMPLATES.items():
        best = 0.0
        for ch in chars:
            for f in (0.75, 0.85, 0.95, 1.05, 1.18, 1.32):
                t = _template(ch, 4 * il * f)
                if t is None:
                    continue
                # 크기 차이가 너무 크면 건너뜀
                if not (0.6 <= t.shape[0] / max(1, ink.shape[0]) <= 1.7 and 0.6 <= t.shape[1] / max(1, ink.shape[1]) <= 1.7):
                    continue
                best = max(best, _iou_centered(ink, t))
        out[key] = best
    return out


def stroke_mask(shape, strokes, radius):
    """붓 자국(점 목록들)을 그림 크기의 마스크로."""
    m = np.zeros(shape[:2], np.uint8)
    r = max(1, int(round(radius)))
    for pts in strokes:
        pts = [(int(round(x)), int(round(y))) for x, y in pts]
        if len(pts) == 1:
            cv2.circle(m, pts[0], r, 1, -1)
        for a, b in zip(pts, pts[1:]):
            cv2.line(m, a, b, 1, thickness=2 * r, lineType=cv2.LINE_8)
            cv2.circle(m, b, r, 1, -1)
        if pts:
            cv2.circle(m, pts[0], r, 1, -1)
    return m


def _fit_poly(mask, il):
    """열마다 잉크 가운데 → 4차식(어긋난 조각 제외) → 점 목록(그림 좌표)."""
    cols = [(c, float(np.nonzero(mask[:, c])[0].mean())) for c in range(mask.shape[1]) if mask[:, c].any()]
    if len(cols) < 6:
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
    return [(float(x), float(np.polyval(co, x))) for x in np.arange(x0, x1 + 1, 3.0)]


def analyze(gray, strokes, radius, staff_ys_all, heads, il):
    """칠한 영역의 잉크를 읽어 후보를 가능성 순으로 돌려준다.
    staff_ys_all: 그 줄 보표들의 오선 y 목록들(그림 좌표), heads: 머리 상자 (x, y, w, h) 목록(그림 좌표).
    반환 {"cands": [(key, score), ...], "geom": {...}} 또는 None(잉크 없음)."""
    H, W = gray.shape[:2]
    m = stroke_mask(gray.shape, strokes, radius)
    ys_, xs_ = np.nonzero(m)
    if not len(xs_):
        return None
    pad = int(il)
    X0, X1 = max(0, xs_.min() - pad), min(W, xs_.max() + pad + 1)
    Y0, Y1 = max(0, ys_.min() - pad), min(H, ys_.max() + pad + 1)
    ink = ((gray[Y0:Y1, X0:X1] < 150) & (m[Y0:Y1, X0:X1] > 0)).astype(np.uint8)
    raw = ink.copy()
    # 알고 있는 것은 뺀다: 오선 줄(자리를 아는 행), 음표 머리, 기둥(세로로 긴 선)
    for ys in staff_ys_all:
        for ly in ys:
            r0, r1 = int(ly - 0.12 * il) - Y0, int(ly + 0.12 * il) + 1 - Y0
            if r1 > 0 and r0 < ink.shape[0]:
                ink[max(0, r0):min(ink.shape[0], r1), :] = 0
    for hx, hy, hw, hh in heads:
        c0, c1 = int(hx - 0.1 * il) - X0, int(hx + hw + 0.1 * il) - X0
        r0, r1 = int(hy - 0.1 * il) - Y0, int(hy + hh + 0.1 * il) - Y0
        if c1 > 0 and r1 > 0 and c0 < ink.shape[1] and r0 < ink.shape[0]:
            ink[max(0, r0):r1, max(0, c0):c1] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(5, int(il * 0.45)))))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, int(1.2 * il)))))
    has_vertical = bool(vl.any())             # 세로 획(임시표·f의 기둥 등)이 있으면 이음줄·쐐기·테누토가 아니다
    ink = ink & (1 - vl)
    n, lab, st, _c = _ccs(ink, 8)
    keep = np.zeros(n, bool)
    for j in range(1, n):
        if st[j][4] >= 4:
            keep[j] = True
    ink = keep[lab].astype(np.uint8)
    yy, xx = np.nonzero(ink)
    if len(xx) < 4:
        # 남은 잉크가 거의 없으면(점 하나 정도) 원래 잉크로 다시 본다
        ink = raw
        yy, xx = np.nonzero(ink)
        if len(xx) < 3:
            return None
    bx0, bx1, by0, by1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    w, h = (bx1 - bx0) / il, (by1 - by0) / il
    area = len(xx)
    fill = area / float(max(1, (bx1 - bx0) * (by1 - by0)))
    cx, cy = X0 + (bx0 + bx1) / 2.0, Y0 + (by0 + by1) / 2.0
    # 열마다 잉크 덩어리 수와 세로 퍼짐
    runs, spread = [], []
    for c in range(bx0, bx1):
        col = ink[by0:by1, c]
        if not col.any():
            continue
        d = np.diff(np.concatenate([[0], col.astype(int), [0]]))
        runs.append(int((d == 1).sum()))
        nz = np.nonzero(col)[0]
        spread.append(nz.max() - nz.min() + 1)
    runs_avg = float(np.mean(runs)) if runs else 1.0
    q = max(1, len(spread) // 5)
    sp_l = float(np.mean(spread[:q])) if spread else 0.0
    sp_r = float(np.mean(spread[-q:])) if spread else 0.0

    sc = {k: 0.02 for k in KINDS}
    geom = {"box": (X0 + bx0, Y0 + by0, X0 + bx1, Y0 + by1), "center": (cx, cy)}
    small = max(w, h) <= 0.9
    # 점 모양(스타카토·부점)
    if small and fill >= 0.4 and 0.4 <= (w / max(h, 1e-3)) <= 2.5:
        near = None
        for hx, hy, hw, hh in heads:
            hcx, hcy = hx + hw / 2.0, hy + hh / 2.0
            dxn, dyn = (cx - hcx) / il, (cy - hcy) / il
            if 0.5 <= dxn <= 2.2 and abs(dyn) <= 0.7:
                near = "dot"
                break
            if abs(dxn) <= 0.8 and 0.5 <= abs(dyn) <= 3.0:
                near = near or "staccato"
        sc["dot"] = 0.9 if near == "dot" else 0.35
        sc["staccato"] = 0.9 if near == "staccato" else 0.4
    # 테누토(짧은 가로선)
    if h <= 0.5 and 0.5 <= w <= 2.4 and fill >= 0.45 and not has_vertical:
        sc["tenuto"] = 0.85
    # [v7.00] 온쉼표·2분쉼표(꽉 찬 네모: 폭 1.0~1.8칸, 높이 0.35~0.7칸)
    if 0.35 <= h <= 0.7 and 1.0 <= w <= 1.8 and fill >= 0.82:
        sc["rest:1"], sc["rest:2"] = 0.9, 0.88
    # 긴 선: 쐐기 또는 이음줄
    if w >= 1.2 and not has_vertical:
        two_lines = runs_avg >= 1.5 or max(sp_l, sp_r) >= 2.2 * max(1.0, min(sp_l, sp_r))
        if w >= 2.0 and two_lines and abs(sp_r - sp_l) >= 0.35 * il:
            k = "cresc" if sp_r > sp_l else "decresc"
            sc[k] = 0.9
            sc["decresc" if k == "cresc" else "cresc"] = 0.3
            # 쐐기 자리: 가운데 선 높이와 벌어진 쪽 높이
            geom["hairpin"] = (X0 + bx0, X0 + bx1, cy, float(max(by1 - by0, 0.6 * il)))
        poly = _fit_poly(ink[by0:by1, bx0:bx1], il)
        if poly is not None:
            pts = [(X0 + bx0 + px, Y0 + by0 + py) for px, py in poly]
            geom["poly"] = pts
            ys_p = [p[1] for p in pts]
            base = (ys_p[0] + ys_p[-1]) / 2.0
            sag = max(abs(y - base) for y in ys_p)
            if runs_avg <= 1.4 and (sag >= 0.15 * il or h >= 0.3):
                sc["slur"] = max(sc["slur"], 0.8 if not two_lines else 0.45)
                sc["tie"] = max(sc["tie"], 0.6 if not two_lines else 0.3)
        if "hairpin" not in geom:
            geom["hairpin"] = (X0 + bx0, X0 + bx1, cy, float(max(by1 - by0, 0.6 * il)))
    # [v2.70] 글꼴 모양 비교(악센트·마르카토·스타카티시모·늘임표·임시표·셈여림) — 기둥은 지우지 않은 잉크로
    tink = raw.copy()
    for ys in staff_ys_all:
        for ly in ys:
            r0, r1 = int(ly - 0.1 * il) - Y0, int(ly + 0.1 * il) + 1 - Y0
            if r1 > 0 and r0 < tink.shape[0]:
                tink[max(0, r0):min(tink.shape[0], r1), :] = 0
    for hx, hy, hw, hh in heads:
        c0, c1 = int(hx) - X0, int(hx + hw) - X0
        r0, r1 = int(hy) - Y0, int(hy + hh) - Y0
        if c1 > 0 and r1 > 0 and c0 < tink.shape[1] and r0 < tink.shape[0]:
            tink[max(0, r0):r1, max(0, c0):c1] = 0
    tink = cv2.morphologyEx(tink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(il * 0.3)))))
    ty, tx = np.nonzero(tink)
    if len(tx) >= 6:
        crop = tink[ty.min():ty.max() + 1, tx.min():tx.max() + 1] > 0
        geom["tbox"] = (X0 + tx.min(), Y0 + ty.min(), X0 + tx.max() + 1, Y0 + ty.max() + 1)
        tm = match_templates(crop, il)
        geom["iou"] = tm
        for k, v in tm.items():
            # 겹침 0.65 이상이면 글꼴 모양이 뚜렷이 맞음 → 규칙 판단(0.8~0.9)보다 앞에 둔다
            sc[k] = (0.92 + (v - 0.65) * 0.2) if v >= 0.65 else max(0.02, (v - 0.35) * 2.0)
        # [v2.80] 옥타브: 왼쪽 글자 부분(최대 3.2칸)만
        lw = int(min(crop.shape[1], 3.2 * il))
        left = crop[:, :lw]
        lys = np.nonzero(left.any(axis=1))[0]
        if len(lys):
            left = left[lys.min():lys.max() + 1]
            for k, ch in OTTAVA.items():
                best = 0.0
                for f in (0.75, 0.9, 1.05, 1.2, 1.35):
                    t = _template(ch, 4 * il * f)
                    if t is not None and 0.6 <= t.shape[0] / max(1, left.shape[0]) <= 1.7:
                        best = max(best, _iou_centered(left, t))
                long_ = crop.shape[1] >= 3.5 * il          # 점선까지 칠해야 범위가 생긴다
                sc[k] = ((0.92 + (best - 0.65) * 0.2) if best >= 0.65 else max(0.02, (best - 0.35) * 2.0)) * \
                    (1.0 if long_ else 0.6)
        # [v2.80] 글자 이동 기호(D.C. 등)
        for k, v in match_texts(crop, il).items():
            sc[k] = (0.9 + (v - 0.6) * 0.2) if v >= 0.6 else max(0.02, (v - 0.3) * 1.8)
    # [v3.40] 박자표(C·₵·숫자)와 셋잇단음표('3' + 괄호) — 예전엔 후보에 아예 없었다
    if len(tx) >= 6:
        for k, v in match_timesigs(crop, il).items():
            # 숫자끼리는 겹침 차이가 작아(3/4 0.87 · 5/4 0.80) 기울기를 크게 둔다
            sc[k] = min(0.97, 0.95 + (v - 0.85)) if v >= 0.6 else max(0.02, (v - 0.3) * 1.8)
        tp = find_tuplet3(tink[ty.min():ty.max() + 1, tx.min():tx.max() + 1], il)
        ts_best = max([v_ for k_, v_ in sc.items() if k_ in TIMESIGS] or [0.0])
        # 괄호 없는 '3'만 칠했으면 더 엄격하게(C 박자표 조각 등이 3과 반쯤 닮는다), 박자표가 더 맞으면 박자표
        if tp is not None and (tp[0] >= (0.6 if tp[3] else 0.8)) and not (not tp[3] and ts_best >= 0.92):
            v, dcx, dcy, bracket = tp
            sc["tuplet3"] = 0.95 if bracket else 0.9
            geom["tuplet"] = (X0 + tx.min(), X0 + tx.max() + 1, X0 + tx.min() + dcx, Y0 + ty.min() + dcy, bracket)
    # [v2.90] 계단형 페달 선(가로선 + 양 끝 세로 갈고리, 중간 ^ 꼭지 = 다시 밟기)
    if w >= 3.0 and h <= 2.0:
        rows = ink[by0:by1, bx0:bx1].mean(axis=1)
        ly_ = int(np.argmax(rows))
        # 가로선 띠(±2px)가 폭의 85% 이상을 덮는다 — 꼭지 자리만 잠깐 비고, 글자는 글자 사이가 빈다
        band = ink[max(by0, by0 + ly_ - 2):by0 + ly_ + 3, bx0:bx1].any(axis=0)
        if rows.max() >= 0.6 and band.mean() >= 0.85:
            ly = by0 + ly_
            notches = []
            col_top = [(c, np.nonzero(ink[by0:by1, c])[0].min() + by0) for c in range(bx0, bx1) if ink[by0:by1, c].any()]
            run = []
            for c, t in col_top:
                if ly - t >= 0.45 * il:
                    run.append(c)
                elif run:
                    notches.append(X0 + (run[0] + run[-1]) / 2.0)
                    run = []
            if run:
                notches.append(X0 + (run[0] + run[-1]) / 2.0)
            # 양 끝 갈고리 근처의 '꼭지'는 빼고(끝 갈고리 자체가 위로 서 있을 수 있음)
            notches = [x for x in notches if X0 + bx0 + 0.8 * il < x < X0 + bx1 - 0.8 * il]
            sc["ped_line"] = 0.87
            geom["ped_line"] = (X0 + bx0, X0 + bx1, Y0 + ly, notches)
    # [v2.90] 글리산도: 두 음 사이 비스듬한 곧은 선(물결선도 대략 곧은 띠)
    if w >= 1.5 and runs_avg <= 1.4 and not has_vertical:
        cols_ = [(c, float(np.nonzero(ink[by0:by1, c])[0].mean())) for c in range(bx0, bx1) if ink[by0:by1, c].any()]
        if len(cols_) >= 6:
            cx_ = np.array([c for c, _ in cols_], float)
            cy_ = np.array([y for _, y in cols_], float)
            co = np.polyfit(cx_, cy_, 1)
            resid = float(np.mean(np.abs(np.polyval(co, cx_) - cy_))) / il
            # 휨: 양 끝을 잇는 직선에서 가장 먼 거리 — 이음줄은 휘고, 글리산도는 곧다(물결도 고르게 작다)
            chord_ = cy_[0] + (cy_[-1] - cy_[0]) * (cx_ - cx_[0]) / max(1e-6, cx_[-1] - cx_[0])
            bend = float(np.max(np.abs(cy_ - chord_))) / il
            if 0.15 <= abs(co[0]) <= 2.5 and resid <= 0.25 and bend <= 0.35:
                sc["gliss"] = 0.86
                sc["slur"] = min(sc["slur"], 0.5)
                sc["tie"] = min(sc["tie"], 0.4)
                gx0, gx1 = cx_.min(), cx_.max()
                geom["gliss"] = (X0 + gx0, Y0 + by0 + np.polyval(co, gx0), X0 + gx1, Y0 + by0 + np.polyval(co, gx1))
    # [v2.80] 아르페지오: 세로로 길고 좁은 물결선
    if h >= 1.8 and w <= 1.1 and len(xx) >= 10:
        rows_c = [np.mean(xx[yy == r]) for r in np.unique(yy)]
        wav = float(np.std(rows_c)) / il if len(rows_c) > 4 else 0.0
        if 0.06 <= wav <= 0.45:
            sc["arpeggio"] = 0.88
    # [v2.90] 분명한 테누토(납작하고 꽉 찬 짧은 가로선)는 납작한 꾸밈 모양(턴·모르덴트·트릴)과 부분적으로 겹칠 뿐
    if sc.get("tenuto", 0) >= 0.85:
        for k in ("turn", "mordent", "trill"):
            sc[k] = min(sc.get(k, 0.02), 0.8)
    # [v2.80] 글자 줄(따로 떨어진 비슷한 높이의 조각 3개 이상이 가로로) → 선 기호(이음줄·쐐기)는 물러서고
    # 글자 이동 기호를 앞으로, 단일 글꼴 기호는 조금 낮춘다
    if len(tx) >= 6:
        nc_, lab_, st_, _cc = _ccs((tink > 0).astype(np.uint8), 8)
        parts = [st_[j] for j in range(1, nc_) if st_[j][4] >= 6]
        if len(parts) >= 3:
            hs_ = sorted(p_[3] for p_ in parts)
            med = hs_[len(hs_) // 2]
            similar = sum(1 for p_ in parts if 0.4 * med <= p_[3] <= 2.2 * med)
            span_w = (tx.max() - tx.min()) / il
            if similar >= 3 and span_w >= 2.0 and (ty.max() - ty.min()) / il <= 2.6:
                geom["texty"] = True                  # [v3.00] 글자 줄 — 후보에 '코드 이름…'을 앞쪽에
                for k in ("slur", "tie", "cresc", "decresc", "tenuto", "ped_line", "gliss"):
                    sc[k] = min(sc.get(k, 0.02), 0.25)
                for k in TEMPLATES:
                    sc[k] = sc.get(k, 0.02) * 0.75
                for k in TEXTS:
                    sc[k] = sc.get(k, 0.02) + 0.15
    if len(tx) >= 6 and not geom.get("texty"):
        th_ = (ty.max() - ty.min()) / il
        if 0.8 <= th_ <= 2.4 and (tx.max() - tx.min()) / il <= 6.0 and max(sc.values()) < 0.85:
            geom["texty"] = True                      # 짧은 글자(코드 'C', 'Am7' 등)일 수 있음
    if "tuplet" in geom:                              # 괄호 양 끝 갈고리를 페달 선·이음줄로 읽지 않게
        for k in ("ped_line", "slur", "tie", "cresc", "decresc", "gliss", "tenuto"):
            sc[k] = min(sc.get(k, 0.02), 0.5)
        for k in TEXTS:
            sc[k] = min(sc.get(k, 0.02), 0.5)
        sc["tuplet3"] = max(sc["tuplet3"], max(v_ for k_, v_ in sc.items() if k_ != "tuplet3") + 0.01)
    # [v6.70] 국악 시김새(요성 물결선·퇴성·추성 곡선)와 '원본 모양 그대로' — 모양을 원본 잉크의 윤곽으로 적어 두어
    # 편집 악보에 원본과 똑같이 그린다(글꼴에 없는 낯선 기호도 넣을 수 있게)
    try:
        cnts_, _h = cv2.findContours(ink.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        geom["shape"] = [[(float(X0 + p_[0][0]), float(Y0 + p_[0][1])) for p_ in c_]
                         for c_ in cnts_ if len(c_) >= 3 and cv2.contourArea(c_) >= 2]
    except Exception:
        geom["shape"] = []
    sc["orn_shape"] = 0.45 if geom["shape"] else 0.02
    if len(xx) >= 6 and not has_vertical:
        cols_s = [(c, float(np.nonzero(ink[by0:by1, c])[0].mean())) for c in range(bx0, bx1) if ink[by0:by1, c].any()]
        # 요성: 가로로 길고(1.2칸 이상) 납작한(1.1칸 이하) 선이 위아래로 세 번 이상 출렁인다
        if w >= 1.2 and h <= 1.1 and runs_avg <= 1.6 and len(cols_s) >= 8:
            ys_s = np.array([y for _c, y in cols_s])
            k_ = max(1, int(0.12 * il))
            sm = np.convolve(ys_s, np.ones(2 * k_ + 1) / (2 * k_ + 1), mode="same")
            ext, last, last_y = 0, 0, sm[0]
            for v_ in sm[k_:len(sm) - k_]:
                d_ = v_ - last_y
                if abs(d_) >= 0.07 * il:
                    dr = 1 if d_ > 0 else -1
                    if dr != last:
                        ext += 1
                        last = dr
                    last_y = v_
            if ext >= 3:
                sc["yoseong"] = 0.93
                for k in ("slur", "tie", "gliss", "tenuto", "trill", "mordent", "turn"):
                    sc[k] = min(sc.get(k, 0.02), 0.6)
        # 퇴성·추성: 머리 옆의 작은 곡선(초승달) — 오른쪽 끝이 내려가면 퇴성, 올라가면 추성
        if 0.25 <= w <= 1.6 and 0.3 <= h <= 1.8 and fill <= 0.45 and runs_avg <= 1.8:
            pts_ = np.column_stack(np.nonzero(ink[by0:by1, bx0:bx1]))
            top_ = pts_[pts_[:, 0] == pts_[:, 0].min()][:, 1].mean()
            bot_ = pts_[pts_[:, 0] == pts_[:, 0].max()][:, 1].mean()
            lean = (bot_ - top_) / max(1.0, (bx1 - bx0))         # 아래 끝이 오른쪽이면 +
            if lean >= 0.25:
                sc["toeseong"], sc["chuseong"] = 0.84, 0.7
            elif lean <= -0.25:
                sc["chuseong"], sc["toeseong"] = 0.84, 0.7
            else:
                sc["toeseong"], sc["chuseong"] = 0.76, 0.74
    # [v8.31] 갈고리+요성('C' 모양으로 꺾은 뒤 떠는 소리 — 교과서 진도아리랑·강강술래·사랑가): 왼쪽 갈고리 때문에
    # 전체 키가 커서 위 조건에 안 든다 → 왼쪽 0.9칸을 뺀 꼬리 부분이 납작하고 세 번 이상 출렁이면 요성으로 본다
    if len(xx) >= 6 and w >= 1.8 and h <= 2.4 and sc.get("yoseong", 0) < 0.9:
        # 가장 넓은 한 덩어리(갈고리+물결)만 본다 — 위 음표·아래 가사 잉크가 섞이면 꼬리 키를 잘못 잰다
        nk_, lk_, sk_, _ck = _ccs(ink, 8)
        jbest = max(range(1, nk_), key=lambda j: sk_[j][2], default=0) if nk_ > 1 else 0
        cols_s = []
        if jbest:
            # 가장 넓은 덩어리(물결)와, 그 왼쪽에 붙은(0.6칸 안) 같은 높이대 덩어리(갈고리)를 합친다
            bxw, byw, bww, bhw = (int(v) for v in sk_[jbest][:4])
            sel = [jbest]
            for j in range(1, nk_):
                if j == jbest or sk_[j][4] < 4:
                    continue
                jx, jy, jw, jh = (int(v) for v in sk_[j][:4])
                if jx + jw >= bxw - 0.6 * il and jx < bxw + 0.3 * il and jy < byw + bhw + 0.6 * il \
                        and jy + jh > byw - 0.9 * il and jh <= 1.9 * il:
                    sel.append(j)
            one = np.isin(lk_, sel)
            yy_, xx_ = np.nonzero(one)
            ox0, oy0, ow, oh = int(xx_.min()), int(yy_.min()), int(xx_.max() - xx_.min() + 1), int(yy_.max() - yy_.min() + 1)
            cols_s = [(c, float(np.nonzero(one[oy0:oy0 + oh, c])[0].mean())) for c in range(ox0, ox0 + ow)
                      if one[oy0:oy0 + oh, c].any()]
    if len(xx) >= 6 and w >= 1.8 and h <= 2.4 and sc.get("yoseong", 0) < 0.9 and len(cols_s) >= 12:
        bx0_, bx1_ = cols_s[0][0], cols_s[-1][0] + 1
        # 꼬리 시작: 그 뒤로 모든 세로줄의 잉크 키가 0.75칸 이하인 첫 열
        hts = {c: (lambda nz: (nz.max() - nz.min() + 1) if nz.size else 0)(np.nonzero(one[oy0:oy0 + oh, c])[0])
               for c, _y in cols_s}
        cut = bx1_
        for c, _y in reversed(cols_s):
            if hts[c] > 0.75 * il:
                break
            cut = c
        tail = [(c, y) for c, y in cols_s if c >= cut]
        if len(tail) >= 8 and (bx1_ - cut) >= 1.2 * il and (cut - bx0_) >= 0.3 * il:
            ys_t = np.array([y for _c, y in tail])
            tcols = [c for c, _y in tail]
            th = float(max(np.nonzero(one[oy0:oy0 + oh, c])[0].max() for c in tcols)
                       - min(np.nonzero(one[oy0:oy0 + oh, c])[0].min() for c in tcols)) / il
            k_ = max(1, int(0.12 * il))
            sm = np.convolve(ys_t, np.ones(2 * k_ + 1) / (2 * k_ + 1), mode="same")
            ext, last, last_y = 0, 0, sm[0]
            for v_ in sm[k_:len(sm) - k_]:
                d_ = v_ - last_y
                if abs(d_) >= 0.07 * il:
                    dr = 1 if d_ > 0 else -1
                    if dr != last:
                        ext += 1
                        last = dr
                    last_y = v_
            # 꼬리는 가는 선(세로줄마다 토막 둘 이하, 0.8칸 이하) — 굵은 글자 획 뭉치를 걸러낸다
            one_run = 0
            for c in tcols:
                col_ = one[oy0:oy0 + oh, c].astype(np.int8)
                runs_ = int((np.diff(np.concatenate([[0], col_, [0]])) == 1).sum())
                if runs_ <= 2 and col_.sum() <= 0.8 * il:
                    one_run += 1
            thin_ok = one_run >= 0.8 * len(tcols)
            if th <= 1.3 and ext >= 3 and thin_ok:
                sc["yoseong"] = 0.92
                # 그릴 모양은 갈고리의 세로 획까지 — 세로 획을 뺀 ink 대신 원래 잉크(raw)에서, 이 상자에 걸친 덩어리만
                try:
                    nr, lr, sr, _cr = _ccs(raw, 8)
                    keep_r = np.zeros(raw.shape, np.uint8)
                    for j in range(1, nr):
                        rx, ry, rw, rh, _ra = (int(v) for v in sr[j])
                        if rx < bx1_ and rx + rw > bx0_ and ry < oy0 + oh and ry + rh > oy0 and rh <= 2.6 * il:
                            keep_r[lr == j] = 1
                    cn_, _hh = cv2.findContours(keep_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    shp = [[(float(X0 + p_[0][0]), float(Y0 + p_[0][1])) for p_ in c_]
                           for c_ in cn_ if len(c_) >= 3 and cv2.contourArea(c_) >= 2]
                    if shp:
                        geom["shape"] = shp
                except Exception:
                    pass
                for k in ("slur", "tie", "gliss", "tenuto", "trill", "mordent", "turn"):
                    sc[k] = min(sc.get(k, 0.02), 0.6)
    keys = list(KINDS) + ["arpeggio", "ped_line", "gliss", "tuplet3"] + list(TIMESIGS.keys()) + list(TEMPLATES.keys()) + list(OTTAVA.keys()) + \
        list(TEXTS.keys()) + ["yoseong", "toeseong", "chuseong", "orn_shape"]
    cands = sorted(keys, key=lambda k: -sc.get(k, 0.02))
    return {"cands": [(k, sc.get(k, 0.02)) for k in cands], "geom": geom}
