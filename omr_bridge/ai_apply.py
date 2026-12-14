# omr_bridge/ai_apply.py
# ---------------------------------------------------------------------------
# [v6.00] AI 글자 읽기를 한 페이지에 적용한다(page_builder.build_page에서 부른다).
#   ① 쪽 그림 + 줄 띠를 만든다 → 저장분(캐시)이 있으면 그것을, 없고 키가 풀려 있으면 API에 묻는다
#   ② text_locator로 가사·코드의 자리를 찾는다
#   ③ 줄마다 출처를 고른다:  멀쩡한 PDF 글자 층 > AI + 자리 찾기 > (없음)
#      PDF 글자 층이 멀쩡한 줄은 글자·자리가 모두 정확하므로 그대로 둔다. 글자 층이 없거나(외곽선·스캔)
#      깨진 줄만 AI로 채운다.
#   ④ 곡 정보(제목·작사·작곡·빠르기말)는 PDF 글자 층에 없는 항목만 AI 값으로 채운다.
# AI가 없으면(꺼짐·키 없음·암호문 없음·연결 안 됨) 아무것도 바꾸지 않는다.
# ---------------------------------------------------------------------------
from omr_bridge import ai_text, text_locator as tl


def _clean_text(t: str) -> bool:
    t = (t or "").strip()
    if not t:
        return False
    good = sum(1 for c in t if "가" <= c <= "힣" or c.isalnum() or c in " .,:;/()-·'\"&=♩♪~!?")
    return good >= 0.8 * len(t)


def _pdf_wins(pdf_toks, ai_toks, n_ai=None):
    """그 보표의 가사를 PDF 글자 층으로 둘 것인가: 글자가 멀쩡하고, AI가 읽은 양의 6할 이상일 때만.
    (가사는 그림인데 '<받는소리>' 같은 이름표만 글자 층에 있는 악보 — 이어도사나 — 는 AI 쪽을 쓴다)"""
    n = len(ai_toks) if ai_toks is not None else (n_ai or 0)
    return tl.pdf_row_clean(pdf_toks) and len(pdf_toks) >= 0.6 * n


def _norm(t):
    return "".join(c for c in (t or "") if c.isalnum())


def header_from_info(gray, ctx, il, info, existing):
    """AI 곡 정보 → header_items(원본 자리). PDF 글자 층에서 이미 온 항목은 건드리지 않는다."""
    from omr_bridge.header_layout import find_header_blocks
    staves = ctx.get("staves") or []
    if not staves or not isinstance(info, dict):
        return []
    top = staves[0]
    x_left = (ctx.get("staff_left") or {}).get(0, 0) or 0
    bars0 = [b for b in ((ctx.get("barlines") or {}).get(0) or []) if isinstance(b, (int, float))]
    x_right = max(bars0) if bars0 else gray.shape[1] * 0.95
    title_n = _norm(info.get("title"))
    cred_n = [_norm(x) for x in (info.get("credits_raw") or [])] + \
             [_norm(c.get("name")) for c in (info.get("credits") or []) if isinstance(c, dict)] + [_norm(info.get("origin"))]
    cred_n = [c for c in cred_n if len(c) >= 2]
    for it in existing:                     # PDF 글자 층 항목의 갈래를 AI가 알려 준 역할로 바로잡는다(자리·글자는 그대로)
        n_ = _norm(it.get("text"))
        if not n_ or it.get("kind") not in ("title", "credit", "tempo"):
            continue
        if title_n and n_ == title_n:
            it["kind"] = "title"
        elif any(c in n_ or n_ in c for c in cred_n) and _norm(info.get("tempo_text")) != n_:
            it["kind"] = "credit"
    have = {k: [it for it in existing if it.get("kind") == k and _clean_text(it.get("text"))]
            for k in ("title", "credit", "tempo")}
    try:
        blocks = find_header_blocks(gray, top, x_left, x_right, il)
    except Exception:
        blocks = {}
    span = x_right - x_left

    def box_item(kind, b, text, hr=1.0):
        return dict(kind=kind, x0=float(b[0]), x1=float(b[2]), y=(b[1] + b[3]) / 2.0,
                    h=(b[3] - b[1]) * hr, text=text, src="ai")
    out = []
    title = (info.get("title") or "").strip()
    if title and not have["title"]:
        if "title" in blocks:
            out.append(box_item("title", blocks["title"], title))
        else:
            out.append(dict(kind="title", x0=x_left + span * 0.25, x1=x_left + span * 0.75,
                            y=top - 6.5 * il, h=3.4 * il, text=title, src="ai"))
    lines = [str(s).strip() for s in (info.get("credits_raw") or []) if str(s).strip()]
    if not lines:
        lines = [f"{ai_text.label('role.' + c['role'])} {c['name']}".strip()
                 for c in (info.get("credits") or []) if isinstance(c, dict) and c.get("name")]
    origin = (info.get("origin") or "").strip()
    if origin and not any(origin in ln for ln in lines):
        lines.insert(0, origin)
    if lines and not have["credit"]:
        boxes = list(blocks.get("credit") or [])
        if boxes:
            pitch = (boxes[1][1] - boxes[0][1]) if len(boxes) >= 2 else (boxes[0][3] - boxes[0][1]) * 1.25
            for i, t in enumerate(lines):
                k = i - len(boxes) + 1
                bx = boxes[i] if i < len(boxes) else (boxes[-1][0], boxes[-1][1] + pitch * k,
                                                      boxes[-1][2], boxes[-1][3] + pitch * k)
                out.append(box_item("credit", bx, t))
        else:
            for i, t in enumerate(lines):
                out.append(dict(kind="credit", x0=x_right - 8 * il, x1=x_right,
                                y=top - 4.2 * il - (len(lines) - 1 - i) * 1.8 * il * 1.3, h=1.8 * il,
                                text=t, src="ai"))
    tempo = (info.get("tempo_text") or "").strip()
    if tempo and have["tempo"]:
        # [v6.72] PDF 글자 층에는 '보통 빠르게'만 있고 'Moderato'는 그림 글자인 경우(도레미송) — AI 빠르기말에서
        # 이미 있는 낱말을 뺀 나머지를 그 왼쪽(또는 오른쪽)에 더한다
        ex = have["tempo"][0]
        ex_n = _norm(ex.get("text"))
        rest = [w for w in tempo.split() if _norm(w) and _norm(w) not in ex_n]
        if rest and ex_n and ex_n in _norm(tempo):
            rt = " ".join(rest)
            eh = float(ex.get("h") or 1.6 * il)
            wd = 0.62 * eh * len(rt)
            left = _norm(tempo).index(ex_n) > 0
            x0_ = float(ex["x0"]) - 0.6 * eh - wd if left else float(ex["x1"]) + 0.6 * eh
            out.append(dict(kind="tempo", x0=x0_, x1=x0_ + wd, y=float(ex.get("y", 0)), h=eh,
                            text=rt, src="ai", bold=True))
    if tempo and not have["tempo"]:
        if "tempo" in blocks:
            out.append(box_item("tempo", blocks["tempo"], tempo, 0.75))
        else:
            out.append(dict(kind="tempo", x0=x_left, x1=x_left + 8 * il, y=top - 3.2 * il, h=2.0 * il,
                            text=tempo, src="ai"))
    return out


last_keys = {}                   # [v6.40] {쪽: 저장분 키} — 지금 연 악보의 AI 저장분('AI로 다시 읽기'가 지운다)


def run(score, img, ctx, il, sheet=1, has_pdf_chords=False):
    """한 페이지에 AI 글자를 적용. 반환: dict(chord_items, header_items, notes, report) 또는 None(AI 안 씀)."""
    if not ai_text.settings().get("enabled", True):
        return None
    if sheet == 1 and ai_text.state().get("job") != ai_text.JOB_FAILED:
        ai_text.set_job(ai_text.JOB_IDLE)              # 새 악보 — 앞 악보의 결과 표시를 지운다
    from omr_bridge import ink_check as ik
    uf = ctx.get("_upscale_factor") or 1.0
    gray = ik._gray(img, uf)
    imgs, counts = tl.page_images(gray, ctx)
    if not counts:
        return None
    key = ai_text.cache_key([imgs[0], repr(counts).encode("ascii")])
    if sheet == 1:
        last_keys.clear()
    last_keys[sheet] = key
    data = ai_text.cache_get(key)
    job = ai_text.JOB_CACHED
    if data is None:
        import os
        import threading
        if ai_text.no_requests or not (ai_text.settings().get("auto", True) or ai_text.force_next) \
                or not ai_text.api_key():
            return None
        if threading.current_thread() is threading.main_thread() and not os.environ.get("SPROUTY_AI_SYNC"):
            if ctx.get("_ai_error"):                   # 뒤에서 미리 물었다가 실패 — 이유를 '정보'에 남긴다
                return dict(chord_items=[], header_items=[], report=dict(job=ai_text.JOB_FAILED),
                            notes=["AI 글자 읽기에 실패해 AI 없이 불러왔습니다 — " + ctx["_ai_error"]])
            return None                                # 화면을 멈추지 않는다 — 요청은 작업 스레드에서만(prefetch)
        if ai_text.state().get("availability") in (ai_text.AV_INVALID, ai_text.AV_UNREACHABLE):
            return None                                # 이번 실행에서 이미 실패 — 쪽마다 다시 기다리지 않는다
        ai_text.set_job(ai_text.JOB_RUNNING, f"{sheet}쪽")
        try:
            data = ai_text.request(imgs, counts, first_page=(sheet == 1))
        except ai_text.AiError as ex:
            ai_text.set_job(ai_text.JOB_FAILED, str(ex)[:200])
            return dict(chord_items=[], header_items=[], report=dict(job=ai_text.JOB_FAILED, error=ex.kind),
                        notes=["AI 글자 읽기에 실패해 AI 없이 불러왔습니다 — " + str(ex)[:200]])
        ai_text.cache_put(key, data)
        job = ai_text.JOB_DONE
    known = []
    for dyn in ctx.get("dynamics") or []:
        if dyn.get("w") is not None:
            known.append(((dyn["x"] - dyn["w"] / 2) / uf, (dyn["y"] - dyn["h"] / 2) / uf,
                          (dyn["x"] + dyn["w"] / 2) / uf, (dyn["y"] + dyn["h"] / 2) / uf))
    tokens, chord_items, rows = tl.locate(gray, ctx, data, il, known)
    notes = []
    # [v7.00] 글자 자리를 못 맞춘 가사 줄: 음절 수가 그 줄 음표 수와 꼭 같으면 음표마다 한 음절씩 차례로 붙인다
    # (Sorry Sorry: 글자가 다닥다닥 붙어 그림에서 음절을 가르지 못함 — 음표 32개에 음절 32개)
    n_under = 0
    try:
        _dash = set(getattr(tl, "_DASHES", ()) or ()) | {"-", "–", "—"}
        for r in rows:
            if r["kind"] != "lyrics" or r["status"] in (tl.ST_OK, tl.ST_ADJUSTED) or r.get("band") is None:
                continue
            syl = [t for t in r["texts"] if t not in _dash]
            ns = []
            for m in sorted(score.measures, key=lambda q: q.number):
                if m.system != r["line"]:
                    continue
                seen = set()
                for e in m.elements:
                    if e.kind != "note" or e.is_grace or getattr(e, "staff_no", 1) != r["staff"] or not e.src_bbox \
                            or getattr(e, "tie_stop", False):
                        continue
                    if e.chord_group not in (-1, None):
                        if (e.voice_no, e.chord_group) in seen:
                            continue
                        seen.add((e.voice_no, e.chord_group))
                    ns.append(e)
            ns.sort(key=lambda e: e.src_bbox[0])
            if not syl or len(syl) != len(ns):
                continue
            a_, b_ = r["band"][0], r["band"][1]
            cy, h = (a_ + b_) / 2.0 / 1.0, float(b_ - a_ + 1)
            for e, t in zip(ns, syl):
                tokens.append({"text": t, "x": (e.src_bbox[0] + e.src_bbox[2] / 2.0), "y": cy, "h": h,
                               "line": r["line"], "staff": r["staff"], "row": r["row"], "src": "ai"})
            r["status"] = tl.ST_ADJUSTED
            n_under += 1
    except Exception:
        import traceback
        traceback.print_exc()
    if n_under:
        notes.append(f"글자 자리를 가르지 못한 가사 {n_under}줄은 음절 수가 음표 수와 같아 음표마다 차례로 붙였습니다 — 확인해 주세요")
    # ---- 가사: 보표마다 출처 고르기
    pdf_tokens = list(ctx.get("lyric_tokens") or [])
    by_staff_pdf, by_staff_ai = {}, {}
    for t in pdf_tokens:
        by_staff_pdf.setdefault((t["line"], t.get("staff", 1)), []).append(t)
    for t in tokens:
        by_staff_ai.setdefault((t["line"], t["staff"]), []).append(t)
    merged, n_ai_syl = [], 0
    for k in sorted(set(by_staff_pdf) | set(by_staff_ai)):
        p, a = by_staff_pdf.get(k) or [], by_staff_ai.get(k) or []
        if a and not _pdf_wins(p, a):
            merged += a
            n_ai_syl += sum(1 for t in a if t["text"] != "-")
        else:
            merged += p
    ctx["lyric_tokens"] = merged
    for r in rows:
        k_ = (r["line"], r["staff"])
        r["used"] = (r["kind"] == "lyrics" and k_ in by_staff_ai
                     and not _pdf_wins(by_staff_pdf.get(k_) or [], by_staff_ai[k_]))
    # ---- 코드: PDF 글자 층에 코드가 있으면 그것이 정확하다
    if has_pdf_chords:
        chord_items = []
    n_ch = len(chord_items)
    for r in rows:
        if r["kind"] == "chords":
            r["used"] = (not has_pdf_chords) and r["status"] == tl.ST_OK
    # ---- 곡 정보(1쪽만)
    header = []
    if sheet == 1:
        header = header_from_info(gray, ctx, il, data.get("song_info") or {}, list(ctx.get("header_items") or []))
    bad = [r for r in rows if r["status"] in (tl.ST_MISMATCH, tl.ST_NOTFOUND)
           and not (r["kind"] == "lyrics" and _pdf_wins(by_staff_pdf.get((r["line"], r["staff"])) or [], None, r["n_ai"]))
           and not (r["kind"] == "chords" and has_pdf_chords)]
    if n_ai_syl:
        notes.append(f"AI가 읽은 가사 {n_ai_syl}음절을 원본 글자 자리에 맞춰 넣었습니다")
    if n_ch:
        notes.append(f"AI가 읽은 기타 코드 {n_ch}개를 원본 글자 자리에 맞춰 넣었습니다 — 틀린 코드는 음을 고르고 K로 고치세요")
    if header:
        notes.append("AI가 읽은 곡 정보를 넣었습니다(" + ", ".join(
            sorted({{"title": "제목", "credit": "작사·작곡", "tempo": "빠르기말"}[h["kind"]] for h in header}))
            + ") — '곡 정보'에서 확인하세요")
    for r in bad:
        kind = "가사" if r["kind"] == "lyrics" else "코드"
        where = f"{r['line'] + 1}번째 줄" + ("" if r["staff"] == 1 else f" {r['staff']}번 보표")
        notes.append(f"AI가 읽은 {kind} 한 줄은 자리를 확실히 찾지 못해 넣지 않았습니다({where}, "
                     f"AI {r['n_ai']}개 / 그림 {r['n_found']}개): " + " ".join(r["texts"])[:120])
    if bad:
        job = ai_text.JOB_PARTIAL
    report = dict(job=job, rows=[{k: v for k, v in r.items() if k != "band"} for r in rows],
                  song_info=data.get("song_info") or {}, hints=data.get("musical_hints") or {},
                  n_lyrics=n_ai_syl, n_chords=n_ch, n_bad=len(bad), model=data.get("model"))
    ai_text.set_job(job, f"가사 {n_ai_syl}음절 · 코드 {n_ch}개" + (f" · 확인 {len(bad)}줄" if bad else ""))
    tf_ = str((data.get("song_info") or {}).get("lyric_typeface") or "").lower()      # [v6.60] 가사 글꼴 갈래
    return dict(chord_items=chord_items, header_items=header, notes=notes, report=report,
                lyric_font={"serif": "myeongjo", "sans": "gothic"}.get(tf_))



def prefetch(doc, sheet=1):
    """작업 스레드에서 미리 AI에 물어 저장분에 넣어 둔다(한 페이지 악보: 화면 스레드의 build_page는 저장분만 쓴다)."""
    try:
        if (ai_text.no_requests or not ai_text.settings().get("enabled", True)
                or not (ai_text.settings().get("auto", True) or ai_text.force_next) or not ai_text.api_key()
                or ai_text.state().get("availability") in (ai_text.AV_INVALID, ai_text.AV_UNREACHABLE)):
            return
        from omr_bridge import ink_check as ik
        gray = ik._gray(doc.stacked_bgr, doc.ctx.get("_upscale_factor") or 1.0)
        imgs, counts = tl.page_images(gray, doc.ctx)
        if not counts:
            return
        key = ai_text.cache_key([imgs[0], repr(counts).encode("ascii")])
        if ai_text.cache_get(key) is not None:
            return
        ai_text.set_job(ai_text.JOB_RUNNING, f"{sheet}쪽")
        try:
            ai_text.cache_put(key, ai_text.request(imgs, counts, first_page=(sheet == 1)))
        except ai_text.AiError as ex:
            ai_text.set_job(ai_text.JOB_FAILED, str(ex)[:200])
            doc.ctx["_ai_error"] = str(ex)[:200]
    except Exception:
        import traceback
        traceback.print_exc()
