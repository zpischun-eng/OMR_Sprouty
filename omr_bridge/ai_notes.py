"""[v7.30] AI로 한 마디 읽기 — 원본에서 그 마디 그림만 잘라 Claude에게 음표·쉼표 목록을 받고,
원본 잉크로 하나하나 확인(그 높이·자리에 머리가 정말 있는가)한 뒤 편집 악보에 넣을 마디 내용을 만든다.

쓰임: 가사 글자와 겹친 음표(성가 191번 8마디), 특이한 글꼴처럼 규칙으로 풀기 어려운 마디를 사람이 골라 부른다.
자동 일괄 검증에는 쓰지 않는다(요청마다 몇 초·비용).

안전장치
- AI는 음높이를 한 칸씩 틀리기 쉽다 → 예상 자리 ±1칸에서 원본 머리를 찾아 높이를 원본에 맞춘다(그 자리가 비면 '확인 못 함').
- 이미 인식된 음과 자리·높이가 같으면 그 음(가사·셈여림·원본 상자)을 그대로 쓴다.
- 마디 박 합이 맞는지·확인 못 한 음이 몇 개인지를 함께 돌려주고, 넣을지는 사람이 정한다(되돌리기 가능).

내부 키(길이 이름 등)와 화면 문구는 분리한다: DUR_KEYS는 요청·응답에만, 화면 문구는 NAMES_KO로만 만든다.
"""
import base64
import copy

import numpy as np

from omr_bridge import ai_text
from omr_bridge import ink_check as ik

DUR_KEYS = {"whole": 1, "half": 2, "quarter": 4, "eighth": 8, "16th": 16, "32nd": 32}
NAMES_KO = {1: "온", 2: "2분", 4: "4분", 8: "8분", 16: "16분", 32: "32분"}
_ACC_KO = {1: "♯", -1: "♭", 0: ""}

TOOL = {
    "name": "report_measure_notes",
    "description": "Report every note and rest of the ONE measure shown in the image, left to right.",
    "input_schema": {
        "type": "object",
        "required": ["events"],
        "properties": {
            "events": {"type": "array", "items": {
                "type": "object",
                "required": ["type", "duration", "x"],
                "properties": {
                    "type": {"type": "string", "enum": ["note", "rest"]},
                    "pitches": {"type": "array", "items": {"type": "string"},
                                "description": "sounding pitches of this note or chord, e.g. ['C4'], ['F#4','A4'], "
                                               "['Bb3'] — apply the key signature and accidentals; empty for a rest"},
                    "duration": {"type": "string", "enum": list(DUR_KEYS)},
                    "dots": {"type": "integer", "minimum": 0, "maximum": 2},
                    "tuplet": {"type": ["integer", "null"], "description": "3 for a triplet member, else null"},
                    "voice": {"type": "integer", "enum": [1, 2],
                              "description": "1 normally. Only when the staff carries two independent voices "
                                             "(stems up and stems down with different rhythms): 1 = upper voice "
                                             "(stems up), 2 = lower voice (stems down)"},
                    "x": {"type": "number", "description": "horizontal centre of the note head (or rest) as a "
                                                           "fraction of the image width, 0..1"},
                }}},
            "uncertain": {"type": "string", "description": "short note on anything you were unsure of"},
        },
    },
}

PROMPT = (
    "The image is ONE measure cut from a printed sheet-music page (a little of the neighbouring measures and the "
    "lyrics may show at the edges; ignore anything left of x={xl:.2f} or right of x={xr:.2f}). "
    "Read only the staff whose lines are in the middle of the image.\n"
    "Context: clef {clef}, key signature {key}, time signature {ts}; this measure should hold {cap:g} quarter-note "
    "beats in total. Lyric syllables, chord names and fingering may overlap note heads — they are text, not notes; "
    "a hollow (white) head crossed by a letter stroke is still a half or whole note.\n"
    "Report every note and rest of this measure left to right with the report_measure_notes tool. For chords list "
    "all pitches in one event (heads on one shared stem are one chord). If the staff has two independent voices "
    "(stems up and stems down moving in different rhythms), report both: voice 1 = upper (stems up), voice 2 = lower "
    "(stems down); each voice must fill the whole measure on its own — a head shared by both voices goes in both. "
    "Use scientific pitch (C4 = middle C). Keep 'uncertain' to one short sentence.{hint}"
)

_CLEF_NAME = {"G": "treble (G)", "F": "bass (F)", "C": "alto (C)"}


def _key_name(fifths):
    if not fifths:
        return "none (C major / A minor)"
    return f"{abs(fifths)} {'sharp' if fifths > 0 else 'flat'}{'s' if abs(fifths) > 1 else ''}"


def _parse_pitch(p):
    """'F#4' / 'Bb3' / 'C4' → (step, alter, octave) 또는 None."""
    p = (p or "").strip().replace("♯", "#").replace("♭", "b")
    if len(p) < 2 or p[0].upper() not in ik._STEP:
        return None
    step = p[0].upper()
    rest = p[1:]
    alter = 0
    while rest and rest[0] in "#b":
        alter += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    try:
        octave = int(rest)
    except ValueError:
        return None
    return step, alter, octave


def clef_at(score, m, sn, x):
    staff_clefs = getattr(score, "staff_clefs", None) or {}
    cl = staff_clefs.get(m.system) or []
    clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
    for mm in sorted(score.measures, key=lambda q: q.number):
        if mm.system != m.system or mm.number > m.number:
            continue
        for e in sorted(mm.elements, key=lambda e: e.src_x):
            if e.staff_no == sn and e.clef_change and (mm.number < m.number or e.src_x <= x):
                clef = e.clef_change
    return clef


def crop_measure(gray, x0, x1, ys, il):
    """마디 그림 자르기(페이지 좌표). 반환 (png 바이트, (cx0, cy0, cx1, cy1), 마디 왼쪽·오른쪽의 그림 안 비율)."""
    import cv2
    H, W = gray.shape[:2]
    cx0 = int(max(0, x0 - 1.2 * il))
    cx1 = int(min(W, x1 + 1.2 * il))
    cy0 = int(max(0, ys[0] - 5.0 * il))
    cy1 = int(min(H, ys[4] + 5.5 * il))
    img = gray[cy0:cy1, cx0:cx1]
    # 줄 간격이 12px보다 작으면 키운다(작은 그림에서 높이를 헷갈리지 않게), 너무 크면 줄인다
    f = 1.0
    if il < 14:
        f = 14.0 / il
    elif il > 30:
        f = 30.0 / il
    if f != 1.0:
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", img)
    w = max(1, cx1 - cx0)
    return bytes(buf), (cx0, cy0, cx1, cy1), ((x0 - cx0) / w, (x1 - cx0) / w)


def request(png, clef, fifths, ts_text, cap, xl, xr, hint=""):
    """AI에 묻는다. 실패하면 ai_text.AiError."""
    if not ai_text.api_key():
        raise ai_text.AiError("invalid_key", "no key")
    content = [{"type": "text", "text": PROMPT.format(
        xl=xl, xr=xr, clef=_CLEF_NAME.get(clef, clef), key=_key_name(fifths), ts=ts_text, cap=cap,
        hint=(" " + hint) if hint else "")},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": base64.b64encode(png).decode("ascii")}}]
    return ai_text._call(content, max_tokens=8000, timeout=120, tool=TOOL,     # [v7.43] 2000은 두 성부에서 잘림
                         check=lambda d: isinstance(d.get("events"), list))


def request_cached(png, clef, fifths, ts_text, cap, xl, xr, hint="", cache_only=False):
    """[v7.80] 같은 마디 그림·조건이면 PC에 저장해 둔 답을 쓴다(일괄 검증을 다시 돌려도 AI 요청이 늘지 않게).
    반환 (data, cached)."""
    import hashlib
    import json
    key = hashlib.sha1(png + repr((clef, fifths, ts_text, cap, round(xl, 3), round(xr, 3), hint,
                                   ai_text.model_id(), PROMPT)).encode("utf-8")).hexdigest()
    d = ai_text._root() / "ai_measures"
    p = d / f"{key}.json"
    try:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")), True
    except (OSError, ValueError):
        pass
    if cache_only:                       # [v7.91] 저장분만 볼 때(없으면 None — 한도를 쓰기 전에 확인)
        return None, False
    data = request(png, clef, fifths, ts_text, cap, xl, xr, hint)
    try:
        d.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return data, False


def _y_of(clef, step, octave, top, il):
    dia = octave * 7 + ik._STEP.index(step)
    steps = ik._DIA_TOP.get(clef, 38) - dia
    return top + steps * il / 2.0


def _band_fill(gray, hx0, hx1, yy, il):
    """머리 열(hx0~hx1)에서 yy를 가운데로 한 머리 높이 띠의 잉크 비율(오선·덧줄 행은 뺌)."""
    H = gray.shape[0]
    y0, y1 = int(max(0, yy - 0.42 * il)), int(min(H, yy + 0.42 * il)) + 1
    if y1 - y0 < 3 or hx1 - hx0 < 3:
        return 0.0
    band = gray[y0:y1, int(hx0):int(hx1)] < 140
    rows = band.mean(axis=1)
    keep = rows < 0.9
    return float(rows[keep].mean()) if keep.any() else 0.0


def _find_head(gray, x, y, ys, il, used):
    """예상 자리 근처의 원본 머리: 높이 0, ±1칸 순, 가로 ±1.3칸. 반환 (box, hollow, 칸 차이) 또는 None.
    read_head_at은 칸에 맞춰 띠를 읽을 뿐이라 반 칸 어긋난 자리에서도 머리를 '찾는다' — 머리 열에서 0·±1칸 띠의
    잉크를 견줘 가장 꽉 찬 칸을 높이로 삼는다(AI 높이가 가장 진한 칸과 비슷하면 AI 높이를 둔다)."""
    hit = _find_head_raw(gray, x, y, ys, il, used)
    if hit is None:
        return None
    (hx0, hy0, hx1, hy1), hollow, dk0 = hit
    ycen = y - dk0 * il / 2.0
    fills = {dk: _band_fill(gray, hx0, hx1, ycen - dk * il / 2.0, il) for dk in (-1, 0, 1)}
    best = max(fills, key=fills.get)
    dk = dk0
    if fills[best] > fills[0] + 0.06:
        dk = dk0 + best
    if dk == dk0:
        return hit
    yy = y - dk * il / 2.0
    return (hx0, yy - 0.5 * il, hx1, yy + 0.5 * il), hollow, dk


def _find_head_raw(gray, x, y, ys, il, used):
    for dk in (0, 1, -1):
        yy = y - dk * il / 2.0                     # dk=+1 → 한 칸 위(높은 음)
        for dx in (0.0, -0.5, 0.5, -1.0, 1.0):
            got = ik.read_head_at(gray, x + dx * il, yy, ys, il)
            if got is None:
                continue
            (hx0, hy0, hx1, hy1), hollow = got
            w = hx1 - hx0
            if not (0.75 * il <= w <= 1.8 * il) or abs((hx0 + hx1) / 2.0 - x) > 1.6 * il:
                continue
            hcy = (hy0 + hy1) / 2.0
            if abs(hcy - yy) > 0.3 * il:
                continue
            if any(abs((hx0 + hx1) / 2.0 - ux) < 0.5 * il and abs(hcy - uy) < 0.3 * il for ux, uy in used):
                continue
            return (hx0, hy0, hx1, hy1), hollow, dk
    return None


def _ink_head(gray, x, y, il, used):
    """머리 모양으로 못 읽은 자리(가사 획이 머리를 꿰뚫은 곳 등): 머리 크기 상자의 잉크 비율로만 본다.
    높이 0을 먼저, ±1칸은 0보다 뚜렷이 진할 때만. 반환 (box, 칸 차이) 또는 None."""
    H, W = gray.shape[:2]
    bw, bh = 1.15 * il, 0.8 * il

    def best_at(yy):
        best = (0.0, None)
        for k in range(-6, 7):
            cx = x + k * 0.22 * il
            x0, x1 = int(max(0, cx - bw / 2)), int(min(W, cx + bw / 2))
            y0, y1 = int(max(0, yy - bh / 2)), int(min(H, yy + bh / 2))
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            if any(abs(cx - ux) < 0.5 * il and abs(yy - uy) < 0.3 * il for ux, uy in used):
                continue
            r = float((gray[y0:y1, x0:x1] < 140).mean())
            if r > best[0]:
                best = (r, (x0, y0, x1, y1))
        return best

    r0, b0 = best_at(y)
    if r0 >= 0.35:
        return b0, 0
    for dk in (1, -1):
        r1, b1 = best_at(y - dk * il / 2.0)
        if r1 >= 0.35 and r1 >= r0 + 0.1:
            return b1, dk
    return None


def build(score, m, sn, data, gray, ys, il, crop_box, dy=0.0):
    """AI 응답 → 새 마디 내용(그 보표의 1성부). 반환 dict:
    elements: 새 Element 목록(src 좌표는 원본 '쌓은' 좌표 = 페이지 좌표 + dy)
    lines: 화면에 보일 확인 줄들, confirmed/total, sum_beats, cap, ok(박 합이 맞음)."""
    from score.model import Element, _alter_map
    from score import editing as ed
    cx0, cy0, cx1, cy1 = crop_box
    cw = cx1 - cx0
    clef = clef_at(score, m, sn, (cx0 + cx1) / 2.0 + dy * 0)
    fifths = score.key_at(m.number)
    kmap = _alter_map(fifths)
    top = ys[0]
    old = [e for e in m.elements if e.staff_no == sn]
    used_by = {}
    out, lines = [], []
    n_notes = n_ok = 0
    cg = max([e.chord_group for e in m.elements] + [0]) + 1
    for ev in data.get("events") or []:
        base = DUR_KEYS.get(str(ev.get("duration")))
        if base is None:
            continue
        dots = int(ev.get("dots") or 0)
        trip = ev.get("tuplet") == 3
        try:
            vo = 2 if int(ev.get("voice") or 1) == 2 else 1
        except (TypeError, ValueError):
            vo = 1
        used = used_by.setdefault(vo, [])          # 두 성부가 같이 쓰는 머리는 성부마다 한 번씩 쓸 수 있다
        x = cx0 + float(ev.get("x") or 0.0) * cw
        if ev.get("type") == "rest" or not ev.get("pitches"):
            el = Element(kind="rest", duration_base=base, dotted=dots >= 1, staff_no=sn, voice_no=vo)
            el.double_dot = dots >= 2
            el.src_x = int(x)
            el.src_bbox = (int(x - 0.5 * il), int(ys[1] + dy), int(il), int(2 * il))
            if trip:
                el.in_triplet, el.tup_actual, el.tup_normal = True, 3, 2
            out.append(el)
            lines.append(("rest", f"{NAMES_KO[base]}{'점' * dots}쉼표", el))
            continue
        chord = []
        for p in ev.get("pitches") or []:
            pp = _parse_pitch(p)
            if pp is None:
                continue
            step, alter, octave = pp
            n_notes += 1
            y = _y_of(clef, step, octave, top, il)
            hit = _find_head(gray, x, y, ys, il, used)
            mark = "missing"
            box = None
            ink_only = False
            if hit is None:
                h2 = _ink_head(gray, x, y, il, used)
                if h2 is not None:
                    hit = (h2[0], None, h2[1])
                    ink_only = True
            if hit is not None:
                box, hollow, dk = hit
                used.append(((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0))
                if dk:
                    # 원본 높이에 맞춘다(AI의 한 칸 어긋남) — 글자 이름만 옮기고 조표로 변화표를 다시 정한다
                    dia = octave * 7 + ik._STEP.index(step) + dk
                    nstep, noct = ik._STEP[dia % 7], dia // 7
                    alter = kmap.get(nstep, 0) if alter == kmap.get(step, 0) else alter
                    step, octave = nstep, noct
                    mark = "moved"
                else:
                    mark = "ok"
                if ink_only:
                    mark += "_ink"
                n_ok += 1
            # 이미 인식된 같은 음이면 그것을 쓴다(가사·셈여림·원본 상자 유지)
            same = None
            for e in old:
                if e.kind == "note" and e.src_bbox and (e.step, e.octave) == (step, octave) and \
                        abs((e.src_bbox[0] + e.src_bbox[2] / 2.0) - x) < 1.6 * il and not any(e is q for q in out):
                    same = e
                    break
            if same is not None:
                el = copy.copy(same)
                el.lyrics = dict(same.lyrics or {})
                el.articulations = list(same.articulations or [])
                el.duration_base, el.dotted = base, dots >= 1
                el.double_dot = dots >= 2
                el.alter = alter
                el._ai_src = same                       # 이 음의 원래 음(가사 옮기기에서 '사라진 음'으로 치지 않게)
                mark = "same"
            else:
                el = Element(kind="note", duration_base=base, dotted=dots >= 1, step=step, octave=octave, alter=alter,
                             staff_no=sn, voice_no=vo)
                el.double_dot = dots >= 2
                if box is not None:
                    el.src_bbox = (int(box[0]), int(box[1] + dy), int(box[2] - box[0]), int(box[3] - box[1]))
                    el.src_x = int(box[0])
                else:
                    el.src_bbox = (int(x - 0.6 * il), int(y - 0.5 * il + dy), int(1.2 * il), int(il))
                    el.src_x = int(x - 0.6 * il)
                if alter != kmap.get(step, 0):
                    el.accidental = {1: "sharp", -1: "flat", 0: "natural"}.get(alter)
                el.from_ai = True
            if trip:
                el.in_triplet, el.tup_actual, el.tup_normal = True, 3, 2
            el.voice_no = vo
            chord.append(el)
            lines.append((mark, f"{step}{_ACC_KO.get(alter, '')}{octave} {NAMES_KO[base]}{'점' * dots}음표", el))
        if len(chord) > 1:
            for el in chord:
                el.chord_group = cg
            cg += 1
        elif chord:
            chord[0].chord_group = -1
        out.extend(chord)
    # 박 합
    probe = copy.copy(m)
    probe.elements = [e for e in m.elements if e.staff_no != sn] + out
    cap = ed._capacity_of(score, m)
    sums = {}
    seen = set()
    for e in out:
        if e.chord_group != -1:
            if e.chord_group in seen:
                continue
            seen.add(e.chord_group)
        sums[e.voice_no] = sums.get(e.voice_no, 0.0) + e.quarter_length()
    tot = sums.get(1, 0.0)
    two = 2 in sums
    ok = all(abs(v - cap) < 1e-3 for v in sums.values()) if sums else False
    # 한 성부로 읽었으면 그 보표의 다른 성부(2성부 등)는 그대로 두고 1성부만 바꾼다. 두 성부로 읽었으면 보표 전체를 바꾼다
    return {"elements": out, "lines": lines, "confirmed": n_ok, "total": n_notes,
            "sum_beats": round(tot, 3), "sums": {k: round(v, 3) for k, v in sums.items()}, "two_voices": two,
            "cap": cap, "ok": ok,
            "uncertain": str(data.get("uncertain") or "")[:200], "clef": clef}


def _sig(e):
    return (e.kind, e.voice_no, e.step if e.kind == "note" else None, e.octave if e.kind == "note" else None,
            e.alter if e.kind == "note" else None, e.duration_base, bool(e.dotted), bool(getattr(e, "double_dot", False)))


def same_as_current(m, sn, result):
    """[v7.43] AI 결과가 지금 그 보표(바꿀 성부)와 음·길이가 똑같은가 — 같으면 '바꿀 것이 없음'으로 알린다."""
    voices = {1, 2} if result.get("two_voices") else {1}
    cur = sorted(_sig(e) for e in m.elements if e.staff_no == sn and e.voice_no in voices)
    new = sorted(_sig(e) for e in result["elements"])
    return cur == new


def _carry_beams(old, new):
    """[v7.91] 원래 빔 묶음을 새 음표로 옮긴다: 원래 빔 묶음의 가로 범위 안에 있는 8분음표 이하 새 음표는 그 묶음으로.
    (AI 답에는 빔 정보가 없어, 새 음표가 모두 꼬리로 그려지던 문제 — 그리스도 왕국 16마디·성모송 3마디)"""
    hs = sorted(e.src_bbox[3] for e in old + new if e.kind == "note" and e.src_bbox and e.src_bbox[3] > 0)
    il = hs[len(hs) // 2] if hs else 20.0

    def cx(e):
        return (e.src_bbox[0] + e.src_bbox[2] / 2.0) if e.src_bbox else float(e.src_x or 0)
    rng = {}
    for e in old:
        if e.kind == "note" and isinstance(e.beam_group, int) and e.beam_group != -1:
            r = rng.setdefault(e.beam_group, [cx(e), cx(e)])
            r[0], r[1] = min(r[0], cx(e)), max(r[1], cx(e))
    for e in new:
        if e.kind != "note":
            continue
        g = -1
        if e.duration_base >= 8 and not getattr(e, "is_grace", False):
            for k, (a, b) in rng.items():
                if a - 0.8 * il <= cx(e) <= b + 0.8 * il:
                    g = k
                    break
        e.beam_group = g
    # 묶음에 박 자리가 하나뿐이면(화음 한 개) 빔이 아니다
    onsets = {}
    for e in new:
        if e.kind == "note" and e.beam_group != -1:
            onsets.setdefault(e.beam_group, set()).add(e.chord_group if e.chord_group != -1 else id(e))
    for e in new:
        if e.kind == "note" and e.beam_group != -1 and len(onsets.get(e.beam_group, ())) < 2:
            e.beam_group = -1


def _carry_links(score, old_to_new):
    """[v7.91] 바뀐 음을 가리키던 이음줄·붙임줄·셈여림 쐐기를 새 음으로 옮긴다(잃어버리던 이음줄)."""
    if score is None or not old_to_new:
        return
    for a in list(getattr(score, "arcs", []) or []):
        s_, t_ = old_to_new.get(id(a.start), a.start), old_to_new.get(id(a.stop), a.stop)
        if s_ is a.start and t_ is a.stop:
            continue
        if s_ is t_:
            score.arcs.remove(a)
            continue
        a.start, a.stop = s_, t_
        if s_.kind == "note" and t_.kind == "note":
            same = (s_.step, s_.octave, s_.alter) == (t_.step, t_.octave, t_.alter)
            if a.kind == "tie" and not same:
                a.kind = "slur"
            s_.tie_start, s_.slur_start = (a.kind == "tie"), (a.kind != "tie")
    for h in list(getattr(score, "hairpins", []) or []):
        h.start = old_to_new.get(id(h.start), h.start)
        h.stop = old_to_new.get(id(h.stop), h.stop)


def apply(m, sn, result, score=None):
    """마디 m의 보표 sn 1성부를 결과로 바꾼다(되돌리기 기록은 부르는 쪽에서).
    score를 주면 이음줄·붙임줄·쐐기도 새 음으로 옮긴다."""
    voices = {1, 2, 3, 4} if result.get("two_voices") else {1}
    srcs = [getattr(q, "_ai_src", None) for q in result["elements"]]
    # [v7.92] AI 음과 짝이 된 원래 음은 성부 번호가 달라도(Audiveris가 박을 못 맞춰 음마다 성부를 쪼갠 경우) 바꿔 넣는다.
    # 전에는 1성부만 지워 2·3·4성부로 남은 원래 음이 새 음과 겹쳐 남아, 셋잇단을 붙여도 '!'가 그대로였다(데모곡 11마디).
    keep = [e for e in m.elements if (e.staff_no != sn or e.voice_no not in voices) and not any(e is q for q in srcs)]
    old = [e for e in m.elements if e.staff_no == sn and (e.voice_no in voices or any(e is q for q in srcs))]
    gone = [e for e in m.elements if e.staff_no == sn and e.voice_no in voices
            and not any(e is q for q in result["elements"]) and not any(e is q for q in srcs)]
    old_to_new = {}
    for q in result["elements"]:
        if hasattr(q, "_ai_src"):
            old_to_new[id(q._ai_src)] = q
            del q._ai_src
    new_notes = [e for e in result["elements"] if e.kind == "note"]
    for o in gone:
        if o.kind == "note" and new_notes:
            ox = (o.src_bbox[0] + o.src_bbox[2] / 2.0) if o.src_bbox else float(o.src_x or 0)
            old_to_new[id(o)] = min(new_notes, key=lambda e: abs(((e.src_bbox[0] + e.src_bbox[2] / 2.0)
                                                                   if e.src_bbox else float(e.src_x or 0)) - ox))
    _carry_beams(old, list(result["elements"]))
    _carry_links(score, old_to_new)
    # 사라지는 음에 붙어 있던 가사는 가장 가까운(그 절 가사가 없는) 새 음으로 옮긴다
    for o in gone:
        for verse, ly in (o.lyrics or {}).items():
            cands = [e for e in new_notes if verse not in (e.lyrics or {})]
            if not cands:
                continue
            tgt = min(cands, key=lambda e: abs(e.src_x - o.src_x))
            tgt.lyrics = dict(tgt.lyrics or {})
            tgt.lyrics[verse] = ly
    m.elements = sorted(keep + list(result["elements"]), key=lambda e: (e.src_x, e.staff_no))


def summary_text(result):
    marks = {"ok": "✓ 원본 확인", "moved": "✓ 원본 높이로 한 칸 옮김", "same": "✓ 이미 있던 음",
             "ok_ink": "✓ 그 자리에 잉크 있음(글자와 겹쳐 모양은 확인 못 함)",
             "moved_ink": "△ 잉크가 한 칸 위·아래에 있어 옮김(모양은 확인 못 함)",
             "missing": "✗ 원본에서 머리를 못 찾음", "rest": ""}
    two = result.get("two_voices")
    rows = []
    for vo in ((1, 2) if two else (1,)):
        if two:
            rows.append("  [위 성부]" if vo == 1 else "  [아래 성부]")
        rows += [f"  {txt}   {marks.get(k, '')}".rstrip() for k, txt, e_ in result["lines"]
                 if not two or e_ is None or e_.voice_no == vo]
    sums = result.get("sums") or {}
    beat = (" · ".join(f"{'위' if v == 1 else '아래'} {sums[v]:g}" for v in sorted(sums)) if two
            else f"{result['sum_beats']:g}")
    head = (f"박 합 {beat} / {result['cap']:g}박 "
            + ("(맞음)" if result["ok"] else "(맞지 않음)")
            + f" · 원본 확인 {result['confirmed']}/{result['total']}음")
    tail = f"\nAI 메모: {result['uncertain']}" if result.get("uncertain") else ""
    return head + "\n\n" + "\n".join(rows) + tail


def after_apply(score, meas, sn, il, mb_box=None, sx=1.0):
    """[v8.20] AI로 마디를 바꾼 뒤 뒷정리.
    ① 그 줄(같은 보표)의 가사를 다시 음표에 붙인다 — 처음 인식 때 이 마디 음이 없어서 가사가 옆 마디 음에 붙어
       있었고, 음이 생긴 뒤에도 그대로라 가사 자리가 틀린 채 남았다(싫어도 싫어도 7마디).
    ② 이 마디 보표 안의 '원본에만 있는 잉크'(붉은 표시·주황 점선) 기록을 지운다 — 이제 음이 있으니 설명된다.
    반환: 다시 붙인 가사 수."""
    from score.model import attach_lyrics
    line = meas.system
    notes = [e for m in score.measures if m.system == line for e in m.elements
             if e.kind == "note" and getattr(e, "staff_no", 1) == sn]
    toks = []
    for e in notes:
        for row, ly in list((e.lyrics or {}).items()):
            tk = ly.get("_tk") if isinstance(ly, dict) else None
            if tk is None and isinstance(ly, dict) and ly.get("x") is not None:
                tk = {"text": ly.get("text", ""), "x": ly["x"], "y": ly.get("y"), "h": ly.get("h") or il,
                      "line": line, "staff": sn, "row": row}
                if ly.get("hdy") is not None:
                    tk.update(hdy=ly["hdy"], hw=ly.get("hw"))
            if tk is not None:
                tk = dict(tk, line=line, staff=sn, row=row)
                toks.append(tk)
        e.lyrics = {}
    n = 0
    if toks:
        n, _miss = attach_lyrics(score, toks, il)
    bd = getattr(meas, "_src_bounds", None)
    blobs = getattr(score, "ink_blobs", None)
    if blobs and bd:
        keep = []
        for b in blobs:
            bx = b.get("box") if isinstance(b, dict) else None
            if bx and b.get("line") in (None, line) and b.get("staff_no") in (None, sn) \
                    and bd[0] <= (bx[0] + bx[2]) / 2.0 <= bd[1]:
                continue
            keep.append(b)
        score.ink_blobs = keep
    return n
