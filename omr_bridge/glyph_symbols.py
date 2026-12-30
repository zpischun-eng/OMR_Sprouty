# omr_bridge/glyph_symbols.py
"""[v11.0] 표준 번호(SMuFL)가 붙은 음악 글꼴의 기호를 빠짐없이 쓴다 — MuseScore 등이 만든 PDF.

pdf_glyphs가 글꼴의 번호를 모양으로 검증한 뒤 알려 준 기호 가운데, 셈여림·페달·주법을 악보 모델에 맞춘다. 기호가 어디에 무엇이 있는지 이미
아는 것이므로 빠진 것은 넣고, 그 자리에 기호가 없는데 읽힌 것(온음표를 pp로 읽은 것 등)은 지운다. 모델에 담을 곳이 없는 기호는 원본 윤곽 그대로 그린다."""

_LETTER = {0xE520: "p", 0xE521: "m", 0xE522: "f", 0xE523: "r", 0xE524: "s", 0xE525: "z", 0xE526: "n"}
_WORD = {0xE529: "pppp", 0xE52A: "ppp", 0xE52B: "pp", 0xE52C: "mp", 0xE52D: "mf", 0xE52E: "pf", 0xE52F: "ff", 0xE530: "fff", 0xE531: "ffff",
         0xE534: "fp", 0xE535: "fz", 0xE536: "sf", 0xE537: "sfp", 0xE538: "sfpp", 0xE539: "sfz", 0xE53A: "sfzp", 0xE53B: "sffz", 0xE53C: "rf", 0xE53D: "rfz"}
_KNOWN_DYN = {"ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "sfz", "sf", "fz", "rfz", "fp"}
_ART = {"accent": "accent", "tenuto": "tenuto", "staccato": "staccato", "staccatissimo": "staccatissimo", "marcato": "marcato"}
_PED, _PED_UP = 0xE650, 0xE655
_SKIP = set(range(0xE000, 0xE010)) | set(range(0xECA0, 0xECF0)) | {0xE0A0}      # 괄호·빠르기말 속의 음표는 다른 단계가 그린다


def _c(g):
    return (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0


def _cx(e):
    return e.src_bbox[0] + e.src_bbox[2] / 2.0


def _cy(e):
    return e.src_bbox[1] + e.src_bbox[3] / 2.0


def _where(groups, y, up=9.0, dn=9.0):
    """가장 가까운 보표 (줄, 보표 번호, 다섯 줄, 간격)"""
    best = None
    for sid, grp in (groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            il = (ys[4] - ys[0]) / 4.0
            d = ys[0] - y if y < ys[0] else y - ys[4] if y > ys[4] else 0.0
            if d <= (up if y < ys[0] else dn) * il and (best is None or d < best[0]):
                best = (d, sid, sn, ys, il)
    return best[1:] if best else None


def _figure(score, g, groups):
    """원본 윤곽 그대로"""
    x, y = _c(g)
    w = _where(groups, y, 14, 14)
    if not w or not g.get("poly"):
        return False
    ms = [m for m in score.measures if m.system == w[0] and getattr(m, "_src_bounds", None)]
    if not ms:
        return False
    m = min(ms, key=lambda q: 0 if q._src_bounds[0] <= x < q._src_bounds[1] else min(abs(q._src_bounds[0] - x), abs(q._src_bounds[1] - x)))
    if any(n.get("kind") == "figure" and abs(n["x"] - x) < 3 and abs(n["y"] - y) < 3 for n in getattr(m, "nav", None) or []):
        return False
    hw, hh = (g["x1"] - g["x0"]) / 2.0, (g["y1"] - g["y0"]) / 2.0
    m.nav = list(getattr(m, "nav", None) or []) + [
        {"kind": "figure", "x": x, "y": y, "h": 2 * hh, "symbol_only": True, "poly": [[(a - hw, b - hh) for a, b in p] for p in g["poly"]],
         "holes": [[(a - hw, b - hh) for a, b in p] for p in g.get("holes") or []]}]
    return True


def trusted(glyphs):
    return any(g.get("code") for g in glyphs or [])


def dynamics(score, glyphs, groups):
    ls = sorted((g for g in glyphs if g.get("code") in _LETTER or g.get("code") in _WORD), key=lambda g: (round(g["oy"] / 4.0), g["x0"]))
    words = []
    for g in ls:
        t = _LETTER.get(g["code"]) or _WORD[g["code"]]
        h = g["y1"] - g["y0"]
        q = next((w for w in words if abs(w["oy"] - g["oy"]) < 0.2 * h and -0.6 * h < g["x0"] - w["x1"] < 0.4 * h), None)
        if q:
            q["t"] += t
            q["x1"], q["y0"], q["y1"] = max(q["x1"], g["x1"]), min(q["y0"], g["y0"]), max(q["y1"], g["y1"])
            q["gs"].append(g)
        else:
            words.append({"t": t, "x0": g["x0"], "x1": g["x1"], "y0": g["y0"], "y1": g["y1"], "oy": g["oy"], "gs": [g]})
    es = [(m, e) for m in score.measures for e in m.elements if e.src_bbox and not e.is_grace]
    n, used = 0, set()
    old = [(e, e.dynamic) for _m, e in es if e.dynamic]
    old += [(e, e.dynamic) for m in score.measures for e in m.elements if e.is_grace and e.dynamic]
    for e, d in old:                                         # 읽어 둔 것 가운데 원본에 그 기호가 없는 것은 지우고, 다시 붙인다
        if d.get("key") in _KNOWN_DYN or d.get("auto"):
            e.dynamic = None
    for w in words:
        if w["t"] not in _KNOWN_DYN:
            for g in w["gs"]:
                n += _figure(score, g, groups)
            continue
        x, y = (w["x0"] + w["x1"]) / 2.0, (w["y0"] + w["y1"]) / 2.0
        s = _where(groups, y)
        if not s:
            continue
        sid, sn, _ys, il = s
        prev = [e for e, d in old if d.get("x") is not None and abs(d["x"] - x) < 2.5 * il and abs((d.get("y") or y) - y) < 2.5 * il and id(e) not in used]
        near = prev or [e for m, e in es if m.system == sid and e.staff_no == sn and not e.dynamic and id(e) not in used] \
            or [e for m, e in es if m.system == sid and abs(e.staff_no - sn) == 1 and not e.dynamic and id(e) not in used]
        if not near:
            for g in w["gs"]:
                n += _figure(score, g, groups)
            continue
        e = min(near, key=lambda q: abs(_cx(q) - x))
        used.add(id(e))
        e.dynamic = {"key": w["t"], "x": float(x), "y": float(y), "auto": True}
        n += 1
    return n


def pedals(score, glyphs, groups):
    ps = [g for g in glyphs if g.get("code") in (_PED, _PED_UP)]
    if not ps:
        return 0
    score.pedals = [p for p in getattr(score, "pedals", None) or [] if p.get("style") == "line"]
    es = [(m, e) for m in score.measures for e in m.elements if e.src_bbox and not e.is_grace]
    rows = {}
    for g in ps:
        x, y = _c(g)
        s = _where(groups, y, 14, 14)
        if s:
            rows.setdefault((s[0], s[1]), []).append((x, y, g))
    n, open_ = 0, None
    for k in sorted(rows):
        for x, y, g in sorted(rows[k], key=lambda t: t[0]):
            near = [e for m, e in es if m.system == k[0] and e.staff_no == k[1]]
            t = min(near, key=lambda e: abs(_cx(e) - x)) if near else None
            if g["code"] == _PED:
                open_ = {"start": t, "stop": None, "x1": x, "y1": y, "x2": None, "y2": None, "auto": True, "h1": float(g["y1"] - g["y0"])}
                score.pedals.append(open_)
            elif open_ is not None and open_["x2"] is None and open_.get("row") in (None, k):
                open_.update(stop=t, x2=x, y2=y, h2=float(g["y1"] - g["y0"]))
            else:
                n += _figure(score, g, groups)
            if open_ is not None:
                open_["row"] = k
            n += 1
    return n


def articulations(score, glyphs, groups):
    """주법: 기호마다 제 음에. 기호가 없는데 읽힌 것은 지운다."""
    gs = [(g, *_c(g)) for g in glyphs if g["key"] in _ART and g.get("code")]
    es = [(m, e) for m in score.measures for e in m.elements if e.kind == "note" and e.src_bbox and e.staff_no <= len((groups or {}).get(m.system) or [])]
    n, left = 0, list(gs)
    for m, e in es:
        ys = groups[m.system][e.staff_no - 1]
        il = (ys[4] - ys[0]) / 4.0
        keep = []
        for q in e.articulations or []:
            if q.get("kind") not in _ART or q.get("dx") is None or q.get("dy") is None:
                keep.append(q)
                continue
            x, y = _cx(e) + q["dx"], _cy(e) + q["dy"]
            t = min((t for t in left if abs(t[1] - x) < 0.8 * il and abs(t[2] - y) < 0.8 * il), key=lambda t: abs(t[1] - x) + abs(t[2] - y), default=None)
            if t is None:
                n += 1
                continue
            left.remove(t)
            keep.append(dict(q, kind=_ART[t[0]["key"]], dx=float(t[1] - _cx(e)), dy=float(t[2] - _cy(e)), above=t[2] < _cy(e)))
        if e.articulations is not None:
            e.articulations = keep
    for g, x, y in left:
        best = None
        for m, e in es:
            ys = groups[m.system][e.staff_no - 1]
            il = (ys[4] - ys[0]) / 4.0
            d = abs(_cy(e) - y)
            if abs(_cx(e) - x) < 1.0 * il and d < 9 * il and (best is None or d < best[0]):
                best = (d, e)
        if best:
            e = best[1]
            e.articulations = list(e.articulations or []) + [{"kind": _ART[g["key"]], "above": y < _cy(e), "dx": float(x - _cx(e)), "dy": float(y - _cy(e))}]
            n += 1
        else:
            n += _figure(score, g, groups)
    return n


def others(score, glyphs, groups):
    """모델에 담을 곳이 없는 기호(괄호 친 임시표의 괄호, 8va의 숫자 등)는 윤곽 그대로."""
    n = 0
    done = set(_LETTER) | set(_WORD) | {_PED, _PED_UP} | _SKIP
    ot = [(o["x1"], o["x2"], o["y"]) for o in getattr(score, "ottavas", None) or []]
    breve = [(_cx(e), _cy(e)) for m in score.measures for e in m.elements if getattr(e, "breve", False) and e.src_bbox]
    for g in glyphs:
        if not g["key"].startswith("sym:") or g["code"] in done:
            continue
        x, y = _c(g)
        if g["code"] in (0xE0A0, 0xE4E2, 0xE4F3) and any(abs(a - x) < 12 and abs(b - y) < 12 for a, b in breve):      # 겹온음표·겹온쉼표는 음으로 그린다
            continue
        h = g["y1"] - g["y0"]
        if 0xE510 <= g["code"] <= 0xE51F and any(a - 2 * h < x < b + 2 * h and abs(v - y) < 2 * h for a, b, v in ot):
            continue
        n += _figure(score, g, groups)
    return n


def run(score, glyphs, groups):
    """반환: 안내 글들"""
    if not trusted(glyphs):
        return []
    a, b, c, d = dynamics(score, glyphs, groups), pedals(score, glyphs, groups), articulations(score, glyphs, groups), others(score, glyphs, groups)
    return [f"원본 글꼴의 기호 번호로 셈여림·페달·주법을 맞췄습니다({a + b + c + d}곳)"] if a + b + c + d else []
