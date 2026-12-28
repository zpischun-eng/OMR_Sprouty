"""[v10.41] 근거 확인 — PDF의 글자 정보(글자 층)는 '무엇인지'를 알려 줄 뿐, '찍혀 있다'는 증거가 아니다.

글꼴이 파일에 들어 있지 않은 PDF는 PC마다 그림이 다르고, 숨은 글자·흰 글자가 든 PDF도 있다. 그래서 글자 정보에서 온 것은
(가사·코드·글자·음악 글꼴 기호) 들어오는 문턱에서 한 번, 원본 그림의 그 자리에 잉크가 있는지 본다. 이 문턱을 지난 것만 뒤 단계가 쓴다.

글자는 한 가지를 더 가린다: 같은 글자 종류(한글/그 밖)가 쪽에서 절반 넘게 비어 있으면 이 PC에 그 글꼴이 없는 것이다. 이때 지우면
가사가 통째로 사라지므로 남기고 알린다. 붙임표는 뜻이 없는 획이라 언제나 잉크를 따른다."""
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
    g = filter_glyphs(ctx, gray)
    out = []
    if n or g:
        out.append(f"PDF 정보에는 있지만 악보에 찍혀 있지 않은 글자 {n}개·기호 {g}개를 그리지 않았습니다")
    if kept:
        out.append(f"이 PC에 없는 글꼴로 쓰인 글자 {kept}개는 원본 그림에 보이지 않지만 글자 정보대로 넣었습니다")
    return out
