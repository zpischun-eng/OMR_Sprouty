"""[v10.41] 근거 확인 — PDF의 글자 정보(글자 층)는 '무엇인지'를 알려 줄 뿐, '찍혀 있다'는 증거가 아니다.

글꼴이 파일에 들어 있지 않은 PDF는 PC마다 그림이 다르고, 숨은 글자·흰 글자가 든 PDF도 있다. 그래서 글자 정보에서 온 것은
(가사·코드·글자·음악 글꼴 기호) 들어오는 문턱에서 한 번, 원본 그림의 그 자리에 잉크가 있는지 본다. 이 문턱을 지난 것만 뒤 단계가 쓴다.

글자는 한 가지를 더 가린다: 같은 글자 종류(한글/그 밖)가 쪽에서 절반 넘게 비어 있으면 이 PC에 그 글꼴이 없는 것이다. 이때 지우면
가사가 통째로 사라지므로 남기고 알린다. 붙임표는 뜻이 없는 획이라 언제나 잉크를 따른다.

[v10.42] 붙임표는 조립하면서 두 갈래로 나뉜다(음표에 붙은 가사 / 떠 있는 표시). v10.40·v10.41은 떠 있는 쪽만 확인해 음표에 붙은 쪽이
그대로 그려졌다(오직 너뿐인 나를 — 실습실). 갈라지기 전인 여기에서 모두 확인하고, 자리와 길이도 여기에서 잰 획으로 정한다."""
import cv2
import numpy as np

DARK = 150
DASHES = set("-‐‑‒–—―−_ㅡ")
KIND_HANGUL, KIND_OTHER, KIND_DASH = "hangul", "other", "dash"


def _dark(gray, x0, y0, x1, y1):
    H, W = gray.shape[:2]
    a = gray[int(max(0, y0)):int(min(H, y1)) + 1, int(max(0, x0)):int(min(W, x1)) + 1]
    return float((a < DARK).mean()) if a.size else None


def _class(text):
    t = (text or "").strip()
    if not t:
        return None
    if all(c in DASHES or c.isspace() for c in t):
        return KIND_DASH
    if not any(c.isalnum() for c in t):
        return None                                          # 쉼표·괄호 같은 작은 글자는 재기 어려워 건드리지 않는다
    return KIND_HANGUL if any("\uac00" <= c <= "\ud7a3" for c in t) else KIND_OTHER


def _printed(gray, it):
    """글자 항목 자리에 잉크가 있나. 모르면 True."""
    h = float(it.get("h") or 0)
    if h <= 0:
        return True
    cx = [c for c in it.get("cxs") or [] if c is not None]
    if cx and isinstance(cx[0], (tuple, list)):
        v = [_dark(gray, c[0] - 0.1 * h, c[2] - 0.1 * h, c[1] + 0.1 * h, c[3] + 0.1 * h) for c in cx]
    elif it.get("x0") is not None:
        v = [_dark(gray, it["x0"], it["y"] - 0.6 * h, it["x1"], it["y"] + 1.2 * h)]
    elif it.get("x") is not None:
        x = float(it.get("x_src", it["x"]))
        v = [_dark(gray, c - 0.45 * h, it["y"] - 0.5 * h, c + 0.45 * h, it["y"] + 0.5 * h) for c in (cx or [x])]
    else:
        return True
    v = [q for q in v if q is not None]
    return not v or max(v) > 0.01


def _dash_stroke(gray, it, words):
    """붙임표 항목의 실제 획 (가운데 x, 가운데 y, 길이). 없으면 None. 있는지와 어디인지를 한 번에 잰다 — 둘을 따로 재면 어긋난다."""
    H, W = gray.shape[:2]
    h = float(it["h"])
    x, y = float(it.get("x_src", it["x"])), float(it["y"]) + float(it.get("hdy") or 0.0)
    rx, ry = max(0.45 * h, 0.75 * float(it.get("hw") or 0)), 0.55 * h
    x0, y0 = int(max(0, x - rx)) - 1, int(max(0, y - ry)) - 1
    x0, y0 = max(0, x0), max(0, y0)
    a = (gray[y0:int(min(H, y + ry)) + 2, x0:int(min(W, x + rx)) + 2] < DARK).astype(np.uint8)
    if a.size == 0:
        return None
    n, _l, st, c = cv2.connectedComponentsWithStats(a, connectivity=8)
    best = None
    for j in range(1, n):
        w, t = int(st[j][2]), int(st[j][3])
        cx, cy = x0 + float(c[j][0]), y0 + float(c[j][1])
        if w < max(4, 0.08 * h) or t > 0.4 * w + 2 or t > 0.2 * h + 1 or st[j][1] == 0 or st[j][1] + t >= a.shape[0]:
            continue
        if w >= a.shape[1] - 1:                              # 창을 가로지르는 줄 = 오선·밑줄
            continue
        if any(abs(cx - u) < 0.42 * k and abs(cy - v) < 0.6 * k for u, v, k in words):      # 옆 글자의 가로획(ㅡ·ㅗ·ㄴ)
            continue
        d = abs(cx - x) + 0.5 * abs(cy - y)
        if best is None or d < best[0]:
            best = (d, cx, cy, float(w), st[j][0] > 0 and st[j][0] + w < a.shape[1])
    return best


def _dash_run(gray, it):
    """옆 글자에 닿아 한 덩어리가 된 붙임표(다시 사랑한다 말할까): 제 상자의 폭을 거의 다 채우는 가는 가로획이 있나."""
    H, W = gray.shape[:2]
    h, hw = float(it["h"]), float(it.get("hw") or 0)
    x, y = float(it.get("x_src", it["x"])), float(it["y"]) + float(it.get("hdy") or 0.0)
    if hw < 6:
        return False
    a, b = int(max(0, x - 0.4 * hw)), int(min(W, x + 0.4 * hw)) + 1
    y0 = int(max(0, y - 0.3 * h))
    z = gray[y0:int(min(H, y + 0.3 * h)) + 1, a:b] < DARK
    if z.size == 0:
        return False
    # 조금 기울거나 굵기가 변하는 획: 세로로 세 줄을 묶어 본다
    m = z.copy()
    m[1:] |= z[:-1]
    m[:-1] |= z[1:]
    for i in np.flatnonzero(m.mean(1) > 0.92):
        if z.sum(0).mean() > 0.2 * h + 2:                    # 글자 덩어리
            return False
        row = (gray[max(0, y0 + i - 1):y0 + i + 2, int(max(0, x - 4 * h)):int(min(W, x + 4 * h))] < DARK).any(0)
        if row.mean() < 0.97:                                # 양옆으로 끝없이 이어지면 오선·밑줄
            return True
    return False


def filter_dashes(ctx, gray):
    """가사 붙임표 가운데 찍혀 있지 않은 것을 뺀다. 반환: 뺀 수."""
    tk = ctx.get("lyric_tokens") or []
    words = [(float(u), float(t["y"]), float(t["h"])) for t in tk if _class(t.get("text")) == KIND_HANGUL and t.get("h")
             for u in ([q for q in t.get("cxs") or [] if q is not None] or [t.get("x_src", t["x"])])]
    out = []
    for t in tk:
        if _class(t.get("text")) != KIND_DASH or not t.get("h") or t.get("x") is None:
            out.append(t)
            continue
        near = [w for w in words if abs(w[0] - t["x"]) < 2.5 * t["h"] and abs(w[1] - t["y"]) < 2.5 * t["h"]]
        q = _dash_stroke(gray, t, near)
        if q is None:
            if _dash_run(gray, t):
                out.append(t)
            continue
        if q[4] and t.get("hw") and (abs(q[2] - t["y"] - float(t.get("hdy") or 0.0)) > 0.08 * t["h"] or q[3] > 1.6 * t["hw"] or q[3] < 0.5 * t["hw"]):
            t["hdy"], t["hw"] = q[2] - t["y"], q[3]          # 글꼴이 달라 글자 상자가 실제 획과 어긋날 때
        out.append(t)
    if len(out) < len(tk):
        ctx["lyric_tokens"] = out
    return len(tk) - len(out)


def filter_texts(ctx, gray):
    """가사·글자 항목 가운데 찍혀 있지 않은 것을 뺀다. 반환: (뺀 수, 글꼴이 없어 남긴 수)."""
    keys = ("lyric_tokens", "text_items")
    seen = []
    for k in keys:
        for it in ctx.get(k) or []:
            c = _class(it.get("text"))
            if c in (KIND_HANGUL, KIND_OTHER):
                seen.append((k, it, c, _printed(gray, it)))
    gone, kept = set(), 0
    for c in (KIND_HANGUL, KIND_OTHER):
        q = [s for s in seen if s[2] == c]
        blank = [s for s in q if not s[3]]
        if blank and 2 * len(blank) >= len(q):
            kept += len(blank)
        else:
            gone.update(id(s[1]) for s in blank)
    for k in keys:
        if gone and ctx.get(k):
            ctx[k] = [it for it in ctx[k] if id(it) not in gone]
    return len(gone), kept


def _glyph_ink(gray, g):
    """기호 자리의 잉크 비율. 오선처럼 상자 밖까지 이어지는 가로줄과 옆 기둥은 이 기호의 잉크로 세지 않는다. 모르면 None."""
    H, W = gray.shape[:2]
    x0, x1, y0, y1 = int(round(g["x0"])), int(round(g["x1"])), int(round(g["y0"])), int(round(g["y1"]))
    if x0 < 4 or y0 < 1 or x1 + 5 > W or y1 + 2 > H or x1 - x0 < 3 or y1 - y0 < 3:
        return None
    a = gray[y0 - 1:y1 + 2, x0 - 4:x1 + 5] < DARK
    side = a[:, :2].all(1) & a[:, -2:].all(1)                # 양쪽 밖에서 모두 검은 줄 = 오선·덧줄·빔(한쪽만이면 이웃 글자일 수 있다)
    side = side | np.r_[side[1:], False] | np.r_[False, side[:-1]]
    if (~side).sum() < 3:
        return None
    k = 0 if g["key"].startswith("flag") else max(1, int(0.12 * (x1 - x0)))
    return float(a[~side][:, 4 + k:a.shape[1] - 4 - k].mean())


def filter_glyphs(ctx, gray):
    """음악 글꼴 기호 가운데 그 자리에 잉크가 없는 것을 뺀다. 반환: 뺀 수."""
    gl = ctx.get("glyphs") or []
    out = [g for g in gl if (lambda d: d is None or d > 0.02)(_glyph_ink(gray, g))]
    if len(out) < len(gl):
        ctx["glyphs"] = out
    return len(gl) - len(out)


def run(ctx, gray):
    """쪽마다 한 번. 반환: 알림 목록."""
    if ctx.get("_evidence_done"):
        return []
    ctx["_evidence_done"] = True
    n, kept = filter_texts(ctx, gray)
    n += filter_dashes(ctx, gray)
    g = filter_glyphs(ctx, gray)
    out = []
    if n or g:
        out.append(f"PDF 정보에는 있지만 악보에 찍혀 있지 않은 글자 {n}개·기호 {g}개를 그리지 않았습니다")
    if kept:
        out.append(f"이 PC에 없는 글꼴로 쓰인 글자 {kept}개는 원본 그림에 보이지 않지만 글자 정보대로 넣었습니다")
    return out
