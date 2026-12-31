# omr_bridge/verify.py
# ---------------------------------------------------------------------------
# [v3.60] 일괄 검증 — 악보 폴더를 통째로 인식해 '원본 그림'과 '편집 악보 그림'을 겹쳐 비교한다.
#
# 비교 방법(허용 오차를 둔 겹침 비교):
#   · 그냥 XOR은 쓸 수 없다 — 맞게 읽은 음표도 글꼴·위치가 한두 픽셀 달라 절반이 '다름'으로 나온다.
#   · 그래서 서로 오선 간격의 약 1/3 안에 상대 잉크가 있으면 같은 것으로 본다.
#       miss  = 원본에만 있는 잉크(인식이 빠뜨렸거나 그리지 못한 것)
#       extra = 편집 악보에만 있는 잉크(잘못 읽었거나 위치가 다른 것)
#   · 가사·제목 같은 글자는 편집 악보에 원본과 같은 모양으로 그릴 수 없으므로 따로 센다(유형 'text').
# 차이 덩어리(blob)마다 유형(내부 키)·크기·마디를 적고, 조각 그림(원본 | 편집 악보 | 차이)을 만든다.
# 유형 키는 언어와 무관한 내부 값이고, 화면·보고서 문구는 TYPE_LABELS로 그때 바꾼다.
#
# 결과 폴더:
#   summary.csv   곡(파일)별 점수표          blobs.csv   차이 덩어리 전체 목록
#   index.html    나쁜 순서 보고서(내 PC에서 보기)   pages/   페이지별 차이 그림   crops/   조각 그림
#   items/        파일별 결과(JSON) — 다시 돌리면 끝난 파일은 건너뛴다
#   보내기용 zip  점수표 + 덩어리 목록 + 유형별로 고른 조각 그림(작게)
# ---------------------------------------------------------------------------
import csv
import hashlib
import json
import os
import threading
import time
import traceback
import zipfile
from pathlib import Path

import cv2
import numpy as np


def _ccs(img, conn=8, *a, **k):
    """[v6.30] 빈 그림이면 cv2가 죽으므로 '덩어리 없음'을 돌려준다."""
    import numpy as _np, cv2 as _cv2
    if img is None or img.size == 0 or img.shape[0] < 1 or img.shape[1] < 1:
        return 1, _np.zeros((0, 0), _np.int32), _np.zeros((1, 5), _np.int32), _np.zeros((1, 2), _np.float64)
    return _cv2.connectedComponentsWithStats(_np.ascontiguousarray(img), conn, *a, **k)


EXTS = (".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
VERIFY_VERSION = "8"                    # 비교 방법이 바뀌면 올린다(예전 items 결과를 다시 계산)
GOOD = ("ok", "anacrusis", "time_change")

# 유형(내부 키) → 보고서 문구
TYPE_LABELS = {
    "dot": "점(부점·스타카토·도돌이 점)",
    "head": "음표 머리 크기",
    "vline": "세로선(기둥·세로줄)",
    "hline": "가로로 긴 것(빔·이음줄·셈여림 선·괄호)",
    "moved": "위치·모양이 다름(둘 다 있음)",
    "symbol": "기호 크기(쉼표·임시표·음자리표·셈여림 등)",
    "big": "큰 덩어리(여러 기호·마디 통째)",
    "text": "글자(가사·제목·빠르기말 등)",
}
TYPE_ORDER = ["big", "symbol", "head", "moved", "hline", "vline", "dot"]     # 글자는 덩어리로 세지 않고 text_pct


# ------------------------------------------------------------------ 파일 찾기
def find_scores(folder, out_dir=None):
    """폴더(하위 폴더 포함)의 악보 파일 목록(이름 순). 결과 폴더 안은 뺀다."""
    folder = Path(folder)
    out_dir = Path(out_dir).resolve() if out_dir else None
    found = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        rp = p.resolve()
        if out_dir and (out_dir == rp or out_dir in rp.parents):
            continue
        if any(part.startswith("_sprouty_verify") for part in p.parts):
            continue
        found.append(p)
    return found


def pick_sample(files, limit):
    """limit곡만 고르게 뽑는다(0·None이면 전부) — 앞에서부터가 아니라 전체에 걸쳐."""
    if not limit or limit >= len(files):
        return list(files)
    step = len(files) / float(limit)
    return [files[int(i * step)] for i in range(limit)]


def file_id(path):
    st = os.stat(path)
    h = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8"))
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ 한 파일 → 페이지별 (원본, 편집 악보)
class PageData:
    def __init__(self, page_no, orig_gray, ren_gray, staves, il, boxes, text_boxes=None):
        self.text_boxes = text_boxes or []   # [(x0, y0, x1, y1)] 코드 이름 자리(페이지 좌표) — 글자로 뺀다
        self.page_no = page_no
        self.orig = orig_gray           # 원본(회색)
        self.ren = ren_gray             # 편집 악보(회색, 원본과 같은 크기·좌표)
        self.staves = staves            # [(줄 번호, top, bottom)] — 페이지 좌표
        self.il = il                    # 오선 간격(px)
        self.boxes = boxes              # [(마디 번호, 줄 번호, x0, x1)]


def _gray(bgr):
    if bgr.ndim != 3:
        return bgr
    from omr_bridge.ink_prep import ink_gray, has_color
    # 색 잉크(색음표·빨간 악보)는 인식 때와 같은 기준으로 검게 — 안 그러면 밝은 색 머리가 '원본에 없음'이 된다
    return ink_gray(bgr) if has_color(bgr) else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _staves_from_groups(groups, sy, dy=0.0, h=None):
    out = []
    items = groups.items() if isinstance(groups, dict) else enumerate(groups)
    for line, staves in items:
        for lines in staves:
            top, bot = lines[0] * sy - dy, lines[-1] * sy - dy
            if h is None or (bot > 0 and top < h):
                out.append((line, top, bot))
    return out


# [v7.80] 일괄 검증 'AI로 다시 읽기' — 틀린·확인할 마디를 AI에 읽혀, 원본 잉크·박자로 확인될 때만 바꾼다.
AI_BATCH = {"on": False, "limit": 30, "used": 0}
_ai_lock = threading.Lock()


def _ai_take():
    """AI 요청 하나를 쓸 수 있으면 True(한도 안). 여러 곡이 함께 돌아도 한도를 넘지 않게."""
    with _ai_lock:
        if not AI_BATCH["on"] or AI_BATCH["used"] >= AI_BATCH["limit"]:
            return False
        AI_BATCH["used"] += 1
        return True


def _ai_give_back():
    with _ai_lock:
        AI_BATCH["used"] = max(0, AI_BATCH["used"] - 1)


def _ai_apply(score, targets, lay, sx, gray_of, groups, log):
    """targets: [(마디 번호, 보표 번호, 까닭)] — 차례로 AI에 묻고 확인되면 바꾼다. log에 마디마다 결과를 남긴다."""
    from omr_bridge import ai_notes as _an, ai_text as _ait
    from score import editing as ed
    if not _ait.api_key():
        log.append({"measure": 0, "staff": 0, "result": "no_key", "why": "AI 암호문이 풀려 있지 않음"})
        return 0
    byn = {m.number: m for m in score.measures}
    boxes = {mb.measure.number: mb.bbox for mb in lay.measure_boxes}
    changed = 0
    for num, sn, why in targets:
        m = byn.get(num)
        grp = (groups or {}).get(m.system) if m else None
        if m is None or not grp or sn - 1 >= len(grp) or num not in boxes:
            continue
        rec = {"measure": num, "staff": sn, "target": why}
        try:
            gray, dy = gray_of(m)
            ys = [v - dy for v in grp[sn - 1]]
            il = (ys[4] - ys[0]) / 4.0
            bb = boxes[num]
            x0, x1 = bb[0] / sx, bb[2] / sx
            png, box, (xl, xr) = _an.crop_measure(gray, x0, x1, ys, il)
            clef = _an.clef_at(score, m, sn, (x0 + x1) / 2.0)
            cap = ed._capacity_of(score, m)
            ts_text = f"{score.beats}/{score.beat_type}"
            tsc = getattr(m, "time_sig_change", None)
            if isinstance(tsc, (tuple, list)) and len(tsc) == 2:
                ts_text = f"{tsc[0]}/{tsc[1]}"
            # 저장분은 한도에 세지 않는다 — 먼저 저장분을 보고, 없을 때만 한도를 쓴다
            data, cached = _an.request_cached(png, clef, score.key_at(num), ts_text, cap, xl, xr, cache_only=True)
            if data is None:
                if not _ai_take():
                    log.append({"measure": num, "staff": sn, "result": "limit", "why": "AI 마디 수 한도"})
                    break
                data, cached = _an.request_cached(png, clef, score.key_at(num), ts_text, cap, xl, xr)
            rec["cached"] = cached
            res = _an.build(score, m, sn, data, gray, ys, il, box, dy)
            rec["confirmed"], rec["total"] = res.get("confirmed", 0), res.get("total", 0)
            if not res["elements"]:
                rec.update(result="empty", why="음표를 받지 못함")
            elif _an.same_as_current(m, sn, res):
                rec.update(result="same", why="AI도 지금과 같게 읽음")
            elif not res["ok"]:
                rec.update(result="rejected", why="AI가 읽은 박 합이 마디 길이와 다름")
            elif res["total"] and res["confirmed"] < 0.8 * res["total"]:
                rec.update(result="rejected", why=f"원본 잉크로 확인된 음이 적음({res['confirmed']}/{res['total']})")
            else:
                before = ed.measure_status(m, cap)
                _an.apply(m, sn, res, score)
                rec.update(result="changed", why=f"박 맞음·원본 확인 {res['confirmed']}/{res['total']}"
                                                  + ("" if before == "ok" else f" (전: {before})"))
                changed += 1
        except Exception as ex:
            rec.update(result="error", why=f"{type(ex).__name__}: {ex}"[:160])
        log.append(rec)
    return changed


def _ai_worse(blobs0, blobs1, bad0, bad1, changed):
    """[v7.91] AI로 바꾼 마디 가운데 원본과의 차이가 늘어난 마디(되돌릴 마디). 차이 = 그 마디 덩어리의 miss+extra 합.
    틀린 마디가 새로 생겼거나, 차이가 5% 넘게 늘었으면 더 나빠진 것으로 본다(틀린 마디가 고쳐졌으면 차이가 조금 늘어도 둔다)."""
    def amt(bl):
        d = {}
        for b in bl:
            d[b["measure"]] = d.get(b["measure"], 0) + int(b.get("miss", 0) or 0) + int(b.get("extra", 0) or 0)
        return d
    a0, a1 = amt(blobs0), amt(blobs1)
    out = set()
    for n in changed:
        if n in bad1 and n not in bad0:
            out.add(n)
        elif n in bad0 and n not in bad1:
            continue
        elif a1.get(n, 0) > a0.get(n, 0) * 1.05 + 20:
            out.add(n)
    return out


def source_beat_measures(score, bad, blob_measures):
    """[v7.81] 원본 박 오류 의심 마디: 박 합은 마디 길이와 다르지만 편집 악보가 원본과 똑같이 그려진 마디
    (그 마디에 원본과 다른 잉크 덩어리가 하나도 없음). 원본 표기 자체가 박자와 다른 것이므로 오인식으로 세지 않는다.
    단, 비어 있는 마디, 음표가 다른 마디 자리에 들어간 마디(그림은 같아도 마디 나눔이 틀림), 성부마다 박 합이
    다른 마디(그림은 같아도 성부 나눔이 틀림 — 10월의 어느 멋진 날에 25마디)는 뺀다."""
    out = []
    byn = {m.number: m for m in score.measures}
    for num in bad:
        m = byn.get(num)
        if m is None or num in blob_measures:
            continue
        els = [e for e in m.elements if getattr(e, "kind", "") in ("note", "rest")]
        if not els:
            continue
        # 마디 전체 길이가 원본에서 다른 것만: 성부마다 박 합이 다르면(한 성부만 짧음) 성부 나눔 오인식일 수 있다
        try:
            from score import editing as ed_
            cap = ed_._capacity_of(score, m)
            bv = m.quarter_sum_by_voice(cap)
            pool = ed_._real_voice_pool(m, bv, cap) if len(bv) > 1 else bv
            tots = list(pool.values()) or [m.quarter_sum(cap)]
            if max(tots) - min(tots) > 0.01:
                continue
        except Exception:
            continue
        bd = getattr(m, "_src_bounds", None)
        if bd and bd[1] < 1e8:
            pad = 0.02 * max(1.0, bd[1] - bd[0])
            if any(e.src_bbox and not (bd[0] - pad <= e.src_bbox[0] + e.src_bbox[2] / 2.0 <= bd[1] + pad)
                   for e in els):
                continue
        out.append(num)
    return sorted(out)


def _ai_targets(score, item, pages):
    """AI에 물을 (마디, 보표, 까닭): 틀린 마디는 박이 안 맞는 보표, 확인할 마디는 빠진 기호가 있는 보표."""
    from score import editing as ed
    ctx = getattr(score, "_vctx", None) or {}
    groups, sy, dys = ctx.get("groups") or {}, ctx.get("sy") or 1.0, ctx.get("dys") or [0.0]
    byn = {m.number: m for m in score.measures}
    out = []
    for num in item["bad_measures"]:
        m = byn.get(num)
        if m is None:
            continue
        cap = ed._capacity_of(score, m)
        sums = m.quarter_sum_by_voice(cap)
        sns = sorted({sn for (sn, _v), q in sums.items() if abs(q - cap) > 1e-3}) or [1]
        out += [(num, sn, "bad") for sn in sns]
    for num in item["suspect_measures"]:
        m = byn.get(num)
        grp = groups.get(m.system) if m else None
        if not grp:
            continue
        sns = set()
        for b in item["blobs"]:
            if b.get("suspect") and b["measure"] == num:
                dy = dys[b["page"] - 1] if b["page"] - 1 < len(dys) else 0.0
                cy = (b["y"] + b["h"] / 2.0 + dy) / sy
                sns.add(1 + min(range(len(grp)), key=lambda k: abs((grp[k][0] + grp[k][4]) / 2.0 - cy)))
        out += [(num, sn, "suspect") for sn in sorted(sns or {1})]
    return out


def load_pages(path, progress=None, timeout_sec=900, ai_targets=None, ai_log=None):
    """파일을 인식해 페이지별 비교 자료를 만든다. 반환 (pages, score, 메모들).
    [v7.80] ai_targets가 있으면 그리기 전에 그 마디들을 AI로 다시 읽어(_ai_apply) 확인된 것만 바꾼다."""
    from score import layout as sl, render as sr
    from omr_bridge.page_builder import build_page
    path = str(path)
    if path.lower().endswith(".pdf"):
        from omr_bridge.book import n_pdf_pages, BookJob, BookState, append_page
        if n_pdf_pages(path) > 1:
            job = BookJob(path)
            job.prepare()
            st = BookState()
            for n in range(1, job.n_pages + 1):
                if progress:
                    progress(f"{n}/{job.n_pages}쪽 인식")
                job.process_sheet(n, timeout_sec=timeout_sec)
                doc = job.page_doc(n)
                from omr_bridge.book import carry_time as _carry
                append_page(st, build_page(doc, sheet=n, carry_time=_carry(st)), n,
                            (doc.stacked_bgr.shape[1], doc.stacked_bgr.shape[0]), job.logical_parts(n))
            lay = sl.layout_score_world(st.score, st.by_sys, 1.0, 1.0, st.barlines or None,
                                        staff_groups=st.staff_groups, staff_left_by_line=st.staff_left,
                                        staff_clefs=st.staff_clefs, staff_parts=st.staff_parts)
            st.score._vctx = {"groups": st.staff_groups, "sy": 1.0, "dys": [p.dy_orig for p in st.pages]}
            if ai_targets:
                from omr_bridge import ink_check as _ik

                def _g(m, _job=job, _st=st):
                    pg = int(getattr(m, "page", 1) or 1)
                    return _ik._gray(_job.page_image(pg), 1.0), _st.pages[pg - 1].dy_orig
                if _ai_apply(st.score, ai_targets, lay, 1.0, _g, st.staff_groups, ai_log if ai_log is not None else []):
                    lay = sl.layout_score_world(st.score, st.by_sys, 1.0, 1.0, st.barlines or None,
                                                staff_groups=st.staff_groups, staff_left_by_line=st.staff_left,
                                                staff_clefs=st.staff_clefs, staff_parts=st.staff_parts)
            lay.header_items = st.header_items
            st.score._omr_file = str(job.omr)
            pages = []
            for i, p in enumerate(st.pages):
                w, h = st.page_sizes[i]
                pv = sl.page_view(lay, p.dy_orig)
                pv.no_measure_numbers = True
                img, lm = sr.render(pv, w, h, F=1, return_margin=True, lyric_y_off=p.dy_orig)
                ren = np.array(img.convert("L").crop((lm, 0, lm + w, h)))
                orig = _gray(job.page_image(i + 1))
                staves = _staves_from_groups(st.staff_groups, 1.0, p.dy_orig, h)
                il = _il_of(st.staff_groups, 1.0)
                boxes = [(mb.measure.number, mb.measure.system, mb.bbox[0], mb.bbox[2])
                         for mb in lay.measure_boxes]
                pages.append(PageData(i + 1, orig, ren, staves, il, boxes,
                                      _harmony_boxes(st.score, il, 1.0, 1.0, p.dy_orig, h, st.header_items)))
            return pages, st.score, list(st.warnings)
    from omr_bridge.document_adapter import run_document
    if progress:
        progress("인식")
    doc = run_document(path)
    pm = build_page(doc, sheet=1)
    pm.score.load_notes = pm.notes
    lay = sl.layout_score_world(pm.score, staves_by_system=pm.by_sys, sx=pm.sx, sy=pm.sy, barlines=pm.barlines,
                                staff_groups=pm.staff_groups, staff_left_by_line=pm.staff_left,
                                staff_clefs=pm.staff_clefs, staff_parts=pm.staff_parts)
    pm.score._vctx = {"groups": pm.staff_groups, "sy": pm.sy, "dys": [0.0]}
    if ai_targets:
        from omr_bridge import ink_check as _ik
        g1 = _ik._gray(doc.stacked_bgr, 1.0 / (pm.sx or 1.0))
        if _ai_apply(pm.score, ai_targets, lay, pm.sx or 1.0, lambda m: (g1, 0.0), pm.staff_groups,
                     ai_log if ai_log is not None else []):
            lay = sl.layout_score_world(pm.score, staves_by_system=pm.by_sys, sx=pm.sx, sy=pm.sy,
                                        barlines=pm.barlines, staff_groups=pm.staff_groups,
                                        staff_left_by_line=pm.staff_left, staff_clefs=pm.staff_clefs,
                                        staff_parts=pm.staff_parts)
    lay.header_items = pm.header_items
    pm.score._omr_file = str(doc.ctx.get("_omr_path") or "")
    lay.no_measure_numbers = True
    oh, ow = doc.stacked_bgr.shape[:2]
    img, lm = sr.render(lay, ow, oh, F=1, return_margin=True)
    ren = np.array(img.convert("L").crop((lm, 0, lm + ow, oh)))
    staves = _staves_from_groups(pm.staff_groups, pm.sy)
    boxes = [(mb.measure.number, mb.measure.system, mb.bbox[0], mb.bbox[2]) for mb in lay.measure_boxes]
    il1 = _il_of(pm.staff_groups, pm.sy)
    return [PageData(1, _gray(doc.stacked_bgr), ren, staves, il1, boxes,
                     _harmony_boxes(pm.score, il1, pm.sx, pm.sy, 0.0, oh, pm.header_items))], \
        pm.score, list(doc.warnings)


def brush_candidates(score, orig_bgr, by_sys, sx, sy, barlines, staff_groups, staff_left, staff_clefs,
                     staff_parts, header_items):
    """원본에만 있는 잉크 자리(붓 후보) — diff_candidates의 앞쪽."""
    return diff_candidates(score, orig_bgr, by_sys, sx, sy, barlines, staff_groups, staff_left, staff_clefs,
                           staff_parts, header_items)[0]


def diff_candidates(score, orig_bgr, by_sys, sx, sy, barlines, staff_groups, staff_left, staff_clefs,
                    staff_parts, header_items, with_suspects=False):
    """[v6.50] (원본에만 있는 잉크 자리, 편집 악보에만 있는 잉크 자리). 뒤쪽은 [(x0, y0, x1, y1, 유형)] —
    원본에 없는데 편집 악보에 그려진 기호(지울 후보). 둘 다 오선 위 5칸·아래 4.5칸 안(음악 기호 자리)만."""
    """[v4.10] 붓 후보 자리: 지금 악보를 원본 크기로 그려 원본과 겹쳐 보고, '원본에만 있는 잉크' 덩어리의 상자를
    돌려준다(원본 그림 좌표 [(x0, y0, x1, y1, 유형)]). 글자(가사·코드 이름·제목)와 글꼴 차이는 일괄 검증과 같은
    방법으로 뺀다. 자리만 옮겨 그려진 것('moved')과 편집 악보 쪽이 더 많은 덩어리는 후보가 아니다.
    한 페이지 악보용(편집기에서 불러온 직후·붓을 켤 때 부른다)."""
    from score import layout as sl, render as sr
    lay = sl.layout_score_world(score, staves_by_system=by_sys, sx=sx, sy=sy, barlines=barlines,
                                staff_groups=staff_groups, staff_left_by_line=staff_left,
                                staff_clefs=staff_clefs, staff_parts=staff_parts)
    lay.header_items = header_items
    lay.no_measure_numbers = True
    oh, ow = orig_bgr.shape[:2]
    img, lm = sr.render(lay, ow, oh, F=1, return_margin=True)
    ren = np.array(img.convert("L").crop((lm, 0, lm + ow, oh)))
    staves = _staves_from_groups(staff_groups, sy)
    il = _il_of(staff_groups, sy)
    boxes = [(mb.measure.number, mb.measure.system, mb.bbox[0], mb.bbox[2]) for mb in lay.measure_boxes]
    pd = PageData(1, _gray(orig_bgr), ren, staves, il, boxes,
                  _harmony_boxes(score, il, sx, sy, 0.0, oh, header_items))
    out, extra_out = [], []
    suspects = set()
    res = diff_page(pd)
    miss_mask = res["_masks"][2]
    # [v6.60] '같은 기호가 조금 다른 자리·모양으로 그려진 것'은 표시하지 않는다(숲속을 걸어요의 mf·mp, 뭉게구름·
    # 천 개의 바람의 꼬리·머리): 덩어리 둘레(0.8칸 넓힌 상자) 안의 오선 뺀 잉크 양이 원본과 편집 악보에서
    # 거의 같으면 빠진 것도 남는 것도 아니다.
    kl_ = max(5, int(3 * il))
    def _nostaff(m_):
        u_ = m_.astype(np.uint8)
        return u_ - cv2.morphologyEx(u_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kl_, 1)))
    a_ns, b_ns = _nostaff(res["_masks"][0]), _nostaff(res["_masks"][1])
    px_, py_ = int(round(1.0 * il)), int(round(1.6 * il))
    def _same_amount(bb):
        # 넓힌 상자 안에서 한쪽에 더 많은 잉크가 '이 덩어리의 차이 잉크'의 절반도 안 되면 자리만 다른 것이다
        X0, Y0 = max(0, bb["x"] - px_), max(0, bb["y"] - py_)
        X1, Y1 = bb["x"] + bb["w"] + px_, bb["y"] + bb["h"] + py_
        ao, bo = int(a_ns[Y0:Y1, X0:X1].sum()), int(b_ns[Y0:Y1, X0:X1].sum())
        return abs(ao - bo) < 0.5 * (bb["miss"] + bb["extra"])

    # [v6.60] 기둥 길이·꼬리 모양 차이(뭉게구름: 원본은 두 성부라 기둥이 짧고, 편집 악보는 길게 그려 꼬리가 위에 있음)
    vk_ = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, int(1.5 * il))))
    stems_b = cv2.morphologyEx(res["_masks"][1].astype(np.uint8), cv2.MORPH_OPEN, vk_)
    heads_ = [(g.x, g.y) for g in lay.glyphs if getattr(g.element, "kind", "") == "note"]

    def _stem_flag_only(bb):
        cx, cy = bb["x"] + bb["w"] / 2.0, bb["y"] + bb["h"] / 2.0
        if bb["w"] > 2.2 * il or bb["h"] > 4.0 * il:
            return False
        if bb["extra"] >= bb["miss"]:
            # 편집 악보에만: 그 기둥의 음표 머리가 원본에도 있고, 덩어리가 머리 자리가 아니면 기둥·꼬리 차이
            for gx, gy in heads_:
                if abs(gx - cx) <= 1.3 * il and 0.8 * il < abs(gy - cy) <= 5.0 * il:
                    hx0, hy0 = int(gx - 0.7 * il), int(gy - 0.5 * il)
                    if int(a_ns[max(0, hy0):int(gy + 0.5 * il), max(0, hx0):int(gx + 0.7 * il)].sum()) >= 0.3 * il * il:
                        return True
            return False
        # 원본에만: 작은 덩어리 옆으로 편집 악보의 기둥이 지나가면 꼬리 자리 차이(기둥 끝 너머의 악센트 등은 남는다)
        if bb["h"] > 2.4 * il:
            return False
        X0, X1 = max(0, int(bb["x"] - 0.5 * il)), int(bb["x"] + bb["w"] + 0.5 * il)
        rows = stems_b[bb["y"]:bb["y"] + bb["h"], X0:X1].any(axis=1)
        return rows.size > 0 and rows.mean() >= 0.6
    # [v6.72] 오선 밖의 넓은 기호(셈여림 mf·mp, 크레셴도 쐐기)가 원본과 1~3칸 어긋나게 그려진 것: 한쪽 덩어리 모양이
    # 다른 쪽의 둘레(가로 3칸·세로 2칸)에서 거의 그대로 찾아지면 자리만 다른 것(뭉게구름·숲속을 걸어요의 파랑·빨강 테두리)
    def _shifted_same(bb):
        if bb.get("staff_dist", 0) < 1.0 or bb["w"] < 1.6 * il:
            return False
        src_, dst_ = (b_ns, a_ns) if bb["extra"] >= bb["miss"] else (a_ns, b_ns)
        x0_, y0_, x1_, y1_ = bb["x"], bb["y"], bb["x"] + bb["w"], bb["y"] + bb["h"]
        tm = src_[y0_:y1_, x0_:x1_].astype(np.float32)
        if tm.size == 0 or tm.sum() < 0.1 * il * il or tm.min() == tm.max():
            return False
        X0, Y0 = max(0, int(x0_ - 3 * il)), max(0, int(y0_ - 2 * il))
        X1, Y1 = min(dst_.shape[1], int(x1_ + 3 * il)), min(dst_.shape[0], int(y1_ + 2 * il))
        sr_ = dst_[Y0:Y1, X0:X1].astype(np.float32)
        if sr_.shape[0] < tm.shape[0] or sr_.shape[1] < tm.shape[1] or sr_.sum() < 0.5 * tm.sum():
            return False
        r_ = cv2.matchTemplate(sr_, tm, cv2.TM_CCOEFF_NORMED)
        return float(r_.max()) >= 0.6

    # [v7.00] 줄 머리의 음자리표·조표·박자표·묶음 괄호와 셈여림 글자는 글꼴이 달라 모양·굵기가 다르다 — 원본에도
    # 그 자리에 잉크가 있으면 '편집 악보에만 있는 기호'(파란 점선)로 보지 않는다(그대를 사랑해: 피아노 보표의
    # 음자리표·♭·p 둘레에 파란 점선이 여럿)
    first_x, last_x = {}, {}
    try:
        firsts = {}
        for mb in lay.measure_boxes:
            sid_ = mb.measure.system
            if sid_ not in firsts or mb.bbox[0] < firsts[sid_].bbox[0]:
                firsts[sid_] = mb
        el_x = {}
        for g in lay.glyphs:
            if getattr(g, "element", None) is not None:
                el_x[id(g.element)] = min(el_x.get(id(g.element), 1e9), g.x)
        for sid_, mb in firsts.items():
            xs_ = [el_x[id(e)] for e in mb.measure.elements if id(e) in el_x]
            if xs_:
                first_x[sid_] = min(xs_) - 1.0 * il
        # [v7.94] 줄 끝 '예고 박자표·조표'(줄 마지막 마디 오른쪽 세로줄 뒤) 자리도 같은 글꼴 차이로 본다
        # (통일비빔밥 16마디 끝 12/8 둘레의 파란 점선)
        for mb in lay.measure_boxes:
            sid_ = mb.measure.system
            xs_ = [el_x[id(e)] for e in mb.measure.elements if id(e) in el_x]
            if xs_:
                last_x[sid_] = max(last_x.get(sid_, -1e9), max(xs_) + 2.0 * il)
    except Exception:
        first_x = {}
    sys_span = {}
    for line_, top_, bot_ in staves:
        a_, b_ = sys_span.get(line_, (top_, bot_))
        sys_span[line_] = (min(a_, top_), max(b_, bot_))
    dyn_pts = [(d.x, d.y) for d in (getattr(lay, "dynamics", None) or [])]

    def _font_only(bb):
        if bb["extra"] < bb["miss"]:
            return False
        cx_, cy_ = bb["x"] + bb["w"] / 2.0, bb["y"] + bb["h"] / 2.0
        zone = any((cx_ < first_x.get(l_, -1) or cx_ > last_x.get(l_, 1e12))
                   and t_ - 3 * il <= cy_ <= b2_ + 3 * il for l_, (t_, b2_) in sys_span.items())
        dyn = any(abs(cx_ - dx_) <= 2.2 * il and abs(cy_ - dy_) <= 2.0 * il for dx_, dy_ in dyn_pts)
        if not (zone or dyn):
            return False
        X0, Y0 = max(0, bb["x"] - px_), max(0, bb["y"] - py_)
        X1, Y1 = bb["x"] + bb["w"] + px_, bb["y"] + bb["h"] + py_
        ao, bo = int(a_ns[Y0:Y1, X0:X1].sum()), int(b_ns[Y0:Y1, X0:X1].sum())
        return ao >= 0.3 * bo

    score._diff_blob_measures = {b["measure"] for b in res["blobs"]}   # [v7.81] 원본 박 오류 의심 판정용
    for b in res["blobs"]:
        if b.get("staff_dist", 0) > 4.5:
            continue
        if _same_amount(b) or _stem_flag_only(b) or _shifted_same(b) or _font_only(b):
            continue
        if b["type"] != "moved" and b["extra"] >= 0.15 * il * il and b["extra"] >= 2 * b["miss"]:
            extra_out.append((b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"], b["type"]))
            continue
        if b["type"] == "moved" or b["miss"] < 0.12 * il * il or b["miss"] < 2 * b["extra"]:
            continue
        # 그 덩어리의 '원본에만 있는 잉크'를 가로 토막들로(두 줄에 하나) — 붓이 상자 전체가 아니라 그 잉크만 칠하게.
        # 상자를 통째로 칠하면 옆 음표의 기둥·오선이 섞여 이음줄을 못 읽는다(성가 451번 8마디).
        x0, y0, x1, y1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        sub = miss_mask[y0:y1, x0:x1]
        runs = []
        for r in range(0, sub.shape[0], 2):
            row = sub[r]
            if not row.any():
                continue
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            for s_, e_ in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                runs.append((int(x0 + s_), int(x0 + e_ - 1), int(y0 + r)))
        out.append((x0, y0, x1, y1, b["type"], runs))
        if b.get("suspect"):
            suspects.add(b["measure"])
    if with_suspects:
        return out, extra_out, sorted(suspects)        # [v7.70] 박자는 맞아도 원본 기호가 빠진 마디(편집기 '?' 배지)
    return out, extra_out


def _harmony_boxes(score, il, sx, sy, dy, h, items=None):
    """코드 이름·악보 안 글자(Fine·빠르기말 등)가 그려지는 자리(페이지 좌표 상자) — 원본에서 읽은 위치 둘레."""
    out = []
    for it in items or []:
        if it.get("x0") is None or it.get("y") is None:
            continue
        hh = (it.get("h") or il) * sy
        y = it["y"] * sy - dy
        out.append((it["x0"] * sx - 0.6 * il, y - 0.9 * hh - 0.3 * il, it.get("x1", it["x0"]) * sx + 0.6 * il,
                    y + 0.9 * hh + 0.3 * il))
    for m in score.measures:
        for e in m.elements:
            hm = getattr(e, "harmony", None)
            if not hm or hm.get("x") is None or hm.get("y") is None:
                continue
            x, y = hm["x"] * sx, hm["y"] * sy - dy
            if -3 * il < y < h + 3 * il:
                hw = (hm.get("bw") or 0) * sx / 2.0 + 0.3 * il           # [v10.0] 긴 코드(A/C#dim)는 왼쪽 끝이 상자 밖이었다(성가 231번)
                out.append((x - max(2.0 * il, hw), y - 1.6 * il, x + max(4.5 * il, hw), y + 1.6 * il))
    # [v8.32] 글자 인식 도구가 없어 읽지 못한 그림 글자 자리 — 다섯째 값 "unread": 띠로 덮지 않고, 차이 덩어리 중
    # 음악 기호로 알아보지 못한 것(모름·글자·확신 0.75 미만)만 글자로 뺀다(셋잇단 3·이음줄·음표는 그대로 센다)
    for it in getattr(score, "unread_text", None) or []:
        hh = (it.get("h") or il) * sy
        y = it["y"] * sy - dy
        if -3 * il < y < h + 3 * il:
            if it.get("tempo"):                     # 빠르기 글자(♩=80): 확실한 글자 — 보통 글자 띠처럼 덮는다
                out.append((it["x0"] * sx - 0.6 * il, y - 0.7 * hh - 0.3 * il, it["x1"] * sx + 0.6 * il,
                            y + 0.7 * hh + 0.3 * il))
            else:
                out.append((it["x0"] * sx - 0.3 * il, y - 0.6 * hh - 0.2 * il, it["x1"] * sx + 0.3 * il,
                            y + 0.6 * hh + 0.2 * il, "unread"))
    return out


def _il_of(groups, sy):
    vals = []
    items = groups.values() if isinstance(groups, dict) else groups
    for staves in items:
        for lines in staves:
            if len(lines) >= 5:
                vals.append((lines[-1] - lines[0]) / 4.0 * sy)
    return float(np.median(vals)) if vals else 20.0


# ------------------------------------------------------------------ 한 페이지 비교
def _binarize(gray):
    """잉크(부울). 스캔·사진의 회색 바탕에도 견디게 Otsu 문턱(너무 밝거나 어두우면 150)."""
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = 150 if not (60 <= t <= 215) else t
    return gray < t


def _find_text(miss, staves, il):
    """원본에만 있는 잉크 중 '글자 줄'로 보이는 것(부울 마스크).
    오선 밖(위아래 0.6칸 여유)에 있고, 글자만 한 조각(높이 0.5~3칸)이 같은 높이에 5개 이상 늘어서 있으면 글자 줄."""
    h, w = miss.shape
    n, lab, st, cen = _ccs(miss.astype(np.uint8), 8)
    cand = []
    for j in range(1, n):
        x, y, cw, ch, a = st[j]
        if not (0.5 * il <= ch <= 3.0 * il and cw <= 4.0 * il and a >= 0.08 * il * il):
            continue
        cy = y + ch / 2.0
        if any(top - 0.6 * il <= cy <= bot + 0.6 * il for _l, top, bot in staves):
            continue
        cand.append((cy, x, j, ch))
    text = np.zeros_like(miss)
    if not cand:
        return text
    cand.sort()
    rows, cur = [], [cand[0]]
    for c in cand[1:]:
        if c[0] - cur[-1][0] <= 0.9 * il:
            cur.append(c)
        else:
            rows.append(cur)
            cur = [c]
    rows.append(cur)
    keep = set()
    for r in rows:
        xs = [c[1] for c in r]
        if len(r) >= 5 and (max(xs) - min(xs)) >= 6 * il:
            keep.update(c[2] for c in r)
            # 그 줄 높이의 작은 조각(쉼표·마침표·받침 조각)도 같은 글자 줄
            y0, y1 = min(c[0] for c in r) - 1.2 * il, max(c[0] for c in r) + 1.2 * il
            for j in range(1, n):
                x, y, cw, ch, a = st[j]
                if y0 <= y + ch / 2.0 <= y1 and ch <= 3.0 * il and cw <= 4.0 * il:
                    keep.add(j)
    if keep:
        text = np.isin(lab, list(keep))
    return text


def _text_bands(ink, staves, il):
    """잉크에서 글자 줄 띠(부울 마스크). 오선 밖에서 글자만 한 조각이 같은 높이에 5개 이상, 6칸 넘게 늘어서 있고
    속이 덜 찬(음표 머리처럼 꽉 찬 타원이 아닌 — 덧줄 음표 줄을 글자로 오인하지 않게) 줄."""
    h, w = ink.shape
    n, lab, st, _c = _ccs(ink.astype(np.uint8), 8)
    cand = []
    for j in range(1, n):
        x, y, cw, ch, a = st[j]
        if not (0.45 * il <= ch <= 3.0 * il and 0.15 * il <= cw <= 4.0 * il and a >= 0.06 * il * il):
            continue
        cy = y + ch / 2.0
        if any(top - 0.6 * il <= cy <= bot + 0.6 * il for _l, top, bot in staves):
            continue
        cand.append((cy, x, x + cw, y, y + ch, a / float(cw * ch)))
    band = np.zeros((h, w), bool)
    if not cand:
        return band
    flat = [j for j in range(1, n) if st[j][2] >= 0.25 * il and st[j][3] <= 0.3 * il and st[j][2] >= 1.8 * st[j][3]
            and not any(top - 0.6 * il <= st[j][1] + st[j][3] / 2.0 <= bot + 0.6 * il for _l, top, bot in staves)]
    cand.sort()
    rows, cur = [], [cand[0]]
    for c in cand[1:]:
        if c[0] - cur[-1][0] <= 0.7 * il:
            cur.append(c)
        else:
            rows.append(cur)
            cur = [c]
    rows.append(cur)
    pad = int(0.5 * il)

    def under(r):
        """이 줄이 바로 위 오선 아래로 몇 칸인지(오선 아래 줄이 아니면 None)"""
        cy_ = sorted(c[0] for c in r)[len(r) // 2]
        d = [(cy_ - bot) / il for _l, _t, bot in staves if 0 < cy_ - bot < 7 * il]
        return min(d) if d else None
    lyr = [under(r) for r in rows if len(r) >= 5 and max(c[2] for c in r) - min(c[1] for c in r) >= 6 * il
           and sorted(c[5] for c in r)[len(r) // 2] < 0.6]
    lyr = sorted(v for v in lyr if v is not None)
    for r in rows:
        x0, x1 = min(c[1] for c in r), max(c[2] for c in r)
        fills = sorted(c[5] for c in r)
        # [v9.73] '아 — —'처럼 글자 하나를 길게 끄는 가사(조각 5개 미만): 같은 쪽의 다른 가사 줄과 높이(오선 아래 거리)가 같고,
        # 그 줄에 가사를 끄는 줄표(폭 0.8~1.5칸·두께 0.2칸 안)가 있을 때만 글자 줄로 본다(천 개의 바람이 되어 64마디)
        if len(r) < 5 and lyr and under(r) is not None and min(abs(under(r) - v) for v in lyr) < 0.6:
            q0, q1 = min(c[3] for c in r), max(c[4] for c in r)
            ds = [j for j in range(1, n) if 0.8 * il <= st[j][2] <= 1.5 * il and st[j][3] <= 0.2 * il
                  and q0 <= st[j][1] + st[j][3] / 2.0 <= q1 and any(0 < st[j][0] - c[2] < 30 * il for c in r)]
            if ds:
                for c in r:
                    band[max(0, c[3] - pad):c[4] + pad, max(0, c[1] - pad):c[2] + pad] = True
                for j in ds:
                    band[max(0, st[j][1] - pad):st[j][1] + st[j][3] + pad, max(0, st[j][0] - pad):st[j][0] + st[j][2] + pad] = True
                continue
        # [v10.80] 줄 끝에 홀로 선 가사 한두 자('너', '오늘'): 같은 쪽의 다른 가사 줄 둘 이상과 높이가 꼭 같고, 속이 빈(획으로 된) 글자만 한 조각일 때만
        if len(r) < 5 and len(lyr) >= 2 and under(r) is not None and sorted(abs(under(r) - v) for v in lyr)[1] < 0.3 \
                and max(c[5] for c in r) < 0.5 and max(c[4] - c[3] for c in r) < 2.7 * il and max(c[4] - c[3] for c in r) > 1.2 * il:
            for c in r:
                band[max(0, c[3] - pad):c[4] + pad, max(0, c[1] - pad):c[2] + pad] = True
            continue
        if len(r) < 5 or x1 - x0 < 6 * il or fills[len(fills) // 2] >= 0.6:
            continue
        # 줄을 이루는 글자들의 x 범위만(띄엄띄엄 있는 코드 이름 사이의 음표까지 덮지 않게): 글자 주변만
        y0, y1 = max(0, int(min(c[3] for c in r) - pad)), min(h, int(max(c[4] for c in r) + pad))
        rs = sorted(r, key=lambda c: c[1])
        for c in rs:
            band[y0:y1, max(0, int(c[1] - 1.2 * il)):min(w, int(c[2] + 1.2 * il))] = True
        # [검증 4판] 글자 사이가 5칸 안이면 그 사이도 글자 줄(가사의 붙임표 '-'가 글자에서 떨어져 있어
        # 띠 밖에 남았다 — 전곡 검증의 'dot' 약 2,500개)
        for p_, c in zip(rs, rs[1:]):
            if 0 < c[1] - p_[2] < 5 * il:
                band[y0:y1, max(0, int(p_[2])):min(w, int(c[1]))] = True
        # [v10.90] 음절 사이가 5칸보다 넓을 때의 붙임표와, 길게 끄는 음절의 밑줄(가사 연장선): 글자 줄의 가운데(붙임표)나
        # 글자 밑선(연장선) 높이에 놓인 납작한 조각만. 줄의 다른 곳에 있는 기호는 그대로 견준다
        mid = sorted((c[3] + c[4]) / 2.0 for c in r)[len(r) // 2]
        base = sorted(c[4] for c in r)[len(r) // 2]
        for j in flat:
            fx, fy, fw, fh = st[j][:4]
            fc = fy + fh / 2.0
            dash = fw <= 1.6 * il and abs(fc - mid) <= 0.45 * il and x0 - 40 * il < fx < x1 + 40 * il
            hold = fw > 1.2 * il and abs(fc - base) <= 0.45 * il and any(-0.3 * il < fx - c[2] < 1.2 * il for c in rs)
            if dash or hold:
                band[max(0, fy - 3):fy + fh + 3, max(0, fx - 3):fx + fw + 3] = True
    return band


def _cancel_shifted_stems(a, b, miss, extra, il):
    """기둥·세로줄이 옆으로 조금(0.9칸 안) 어긋난 것은 인식 오류가 아니라 그리기 위치 차이다 —
    원본·편집 악보 양쪽에 짝이 있는 세로선은 차이에서 뺀다(한쪽에만 있는 세로선 = 빠뜨린 기둥·세로줄은 남는다)."""
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(1.6 * il))))
    av = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, kv)
    bv = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, kv)
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * int(0.9 * il) + 1, 1))
    a_ok = (av > 0) & (cv2.dilate(bv, kh) > 0)             # 원본 세로선 중 짝이 있는 것
    b_ok = (bv > 0) & (cv2.dilate(av, kh) > 0)
    kw = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    a_ok = cv2.dilate(a_ok.astype(np.uint8), kw) > 0
    b_ok = cv2.dilate(b_ok.astype(np.uint8), kw) > 0
    return miss & ~a_ok, extra & ~b_ok


def _outside_music(a, staves, il):
    """악보 밖(부울 마스크): 모든 오선에서 7칸 넘게 떨어진 줄(제목·작곡자), 오선 왼쪽 끝보다 1.5칸 넘게 왼쪽
    (파트 이름). 이곳의 원본 잉크는 글자로 본다."""
    h, w = a.shape
    out = np.ones((h, w), bool)
    left = w
    for _l, top, bot in staves:
        y0, y1 = max(0, int(top - 7 * il)), min(h, int(bot + 7 * il))
        out[y0:y1, :] = False
        r = int(min(h - 1, max(0, round(top))))
        row = a[max(0, r - 2):r + 3].any(axis=0)
        run, need = 0, int(5 * il)
        for x in range(w):
            run = run + 1 if row[x] else 0
            if run >= need:
                left = min(left, x - run + 1)
                break
    if left < w:
        out[:, :max(0, int(left - 1.5 * il))] = True
    return out


# [v7.96] 붉은 덩어리(원본에만 있는 잉크)가 '무슨 기호'인지 — 내부 키. 화면 이름은 IDENT_NAMES로만 바꾼다.
IDENT_NAMES = {
    "curve": "이음줄·붙임줄", "wavy": "물결선(떤꾸밈음)", "hairpin": "셈여림 쐐기", "line": "가로선(괄호·빔 등)",
    "dot": "점(셈점·스타카토)", "notehead": "음표 머리", "text": "글자(글자 기호·코드·번호)",
    "accent": "악센트", "marcato": "마르카토", "staccatissimo": "스타카티시모", "fermata": "늘임표",
    "sharp": "올림표", "flat": "내림표", "natural": "제자리표", "trill": "트릴", "mordent": "모르덴트",
    "turn": "턴", "breath": "숨표", "segno": "세뇨", "coda": "코다", "ped": "페달", "ped_up": "페달 뗌",
    "tremolo1": "트레몰로", "tremolo2": "트레몰로", "tremolo3": "트레몰로", "caesura": "카이주라",
    "rest:4": "4분쉼표", "rest:8": "8분쉼표", "rest:16": "16분쉼표", "timesig": "박자표", "tuplet3": "잇단음표 3",
    "dyn": "셈여림", "note": "음표(머리+기둥)", "rest_bar": "온·2분쉼표", "beam": "빔", "flag": "꼬리",
    "unknown": "모르는 기호",
}


def _identify_red(orig_ink, region, il, staves):
    """원본 잉크(오선 뺀)에서 붉은 덩어리 자리의 기호를 알아본다 → (키, 닮은 정도). 모르면 ("unknown", 0).
    차례: 음표 머리·기둥 → 쉼표 막대 → 빔 → 꼬리 → 가는 선(이음줄·물결·쐐기) → 점 → 글꼴 모양 비교 → 글자."""
    from omr_bridge import brush
    ink = (orig_ink & region).astype(np.uint8)
    ys_, xs_ = np.nonzero(ink)
    if len(xs_) < 6:
        return "unknown", 0.0
    ink = ink[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
    H, W = ink.shape
    w_, h_ = W / il, H / il
    fill = float(ink.sum()) / max(1, H * W)
    # 세로 기둥(1.2칸 넘는 세로선)
    vk = max(5, int(1.3 * il))                      # 머리(약 1칸)보다 긴 세로
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk)))
    thick_ = cv2.morphologyEx(vl, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.35 * il)), 1)))
    vl = (vl & (1 - thick_)).astype(np.uint8)       # 가는 것만 기둥(머리·빔 덩어리는 빼고)
    has_stem = bool(vl.any())
    rest = (ink & (1 - vl)).astype(np.uint8)
    n_, lab, st_, _c = cv2.connectedComponentsWithStats(rest, connectivity=8)
    heads, bars, thin = 0, 0, 0
    for k in range(1, n_):
        x, y, w, h, a = st_[k]
        if a < 6:
            continue
        cw, ch = w / il, h / il
        f = a / float(max(1, w * h))
        if 0.85 <= cw <= 1.8 and 0.55 <= ch <= 1.3 and f >= 0.5 and 1.0 <= cw / max(ch, 1e-3) <= 2.2:
            heads += 1
        elif cw >= 1.0 and 0.25 <= ch <= 1.6 and f >= 0.45 and (a / float(max(1, w))) / il >= 0.3:
            bars += 1
        elif f < 0.35 and (cw >= 1.2 or ch >= 1.2):
            thin += 1
    if heads and has_stem:
        return "note", float(heads)
    if heads:
        return "notehead", float(heads)
    if 0.6 <= w_ <= 2.0 and 0.2 <= h_ <= 0.85 and fill >= 0.65 and not has_stem and w_ >= 1.4 * h_:
        return "rest_bar", round(fill, 2)
    if bars and has_stem:
        return "beam", float(bars)
    if has_stem and w_ <= 1.6 and h_ >= 1.2:
        return "flag", 0.5
    if w_ <= 0.7 and h_ <= 0.7 and fill >= 0.45:
        return "dot", round(fill, 2)
    if w_ >= 1.2 and h_ <= 1.8 and not has_stem:
        cols = ink.any(axis=0)
        runs = [int(np.count_nonzero(np.diff(np.r_[0, ink[:, c], 0]) == 1)) for c in range(W) if cols[c]]
        two = sum(1 for r in runs if r >= 2) / float(max(1, len(runs)))
        top = np.array([np.argmax(ink[:, c]) for c in range(W) if cols[c]], float)
        thick = float(ink.sum()) / max(1, cols.sum()) / il
        if two >= 0.6 and h_ >= 0.5 and w_ >= 2.0:
            return "hairpin", round(two, 2)
        if len(top) > 8 and w_ >= 2.0:
            d = np.sign(np.diff(top))
            turns = int(np.count_nonzero(np.diff(d[d != 0]) != 0))
            if turns >= 6 and turns / w_ >= 1.2:
                return "wavy", round(turns / w_, 2)
        if thick <= 0.32:
            return ("curve" if h_ >= 0.3 else "line"), round(1 - thick, 2)
    try:
        tsc = brush.match_timesigs(ink > 0, il) or {}
        if tsc:
            k, v = max(tsc.items(), key=lambda kv: kv[1])
            if v >= 0.82 and h_ >= 2.5:              # 박자표는 오선 높이만큼(글자 C·코드와 헷갈리지 않게)
                return "timesig", round(v, 2)
        sc = brush.match_templates(ink > 0, il) or {}
        n3, _l3, st3, _c3 = cv2.connectedComponentsWithStats(ink, connectivity=8)
        n_big = sum(1 for k in range(1, n3) if st3[k][4] >= 10)
        if sc:
            strict = {"tremolo1", "tremolo2", "tremolo3", "caesura", "staccatissimo", "ped", "ped_up"}
            # 기둥이 있으면 임시표만, 조각이 셋 넘으면(여러 기호가 섞임) 셈여림만 — 아무 모양에나 맞춰 붙이지 않게
            allow = (lambda k: k in ("sharp", "flat", "natural")) if has_stem else \
                (lambda k: k.startswith("dyn:")) if n_big > 3 else (lambda k: True)
            ok = {k: v for k, v in sc.items() if allow(k) and v >= (0.82 if k in strict else 0.66)}
            if ok:
                k, v = max(ok.items(), key=lambda kv: kv[1])
                return ("dyn" if k.startswith("dyn:") else k), round(v, 2)
        tx = brush.match_texts(ink > 0, il) or {}
        if tx:
            k, v = max(tx.items(), key=lambda kv: kv[1])
            if v >= 0.55:
                return "text", round(v, 2)
        t3 = brush.find_tuplet3(ink > 0, il)
        if t3 is not None and t3[0] >= 0.8:
            return "tuplet3", round(t3[0], 2)
    except Exception:
        pass
    n2, _l2, st2, _c2 = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if sum(1 for k in range(1, n2) if st2[k][4] >= 4) >= 2 and 0.5 <= h_ <= 2.0 and w_ >= 0.8 and not has_stem:
        return "text", 0.5
    return "unknown", 0.0


def _classify(bw, bh, miss_px, extra_px, il):
    """차이 덩어리의 유형(내부 키) — 크기·모양·양쪽 잉크 비율로."""
    w_, h_ = bw / il, bh / il
    both = min(miss_px, extra_px) / float(max(1, max(miss_px, extra_px)))
    if w_ >= 4.5 and h_ >= 3.0 or w_ * h_ >= 16:
        return "big"
    if w_ <= 0.9 and h_ <= 0.9:
        return "dot"
    if h_ >= 2.2 and w_ <= 0.8:
        return "vline"
    if w_ >= 2.5 and h_ <= 1.3 or (w_ >= 4.0 and h_ <= 2.5):
        return "hline"
    if both >= 0.35:
        return "moved"
    if w_ <= 2.0 and h_ <= 1.6:
        return "head"
    return "symbol"


def diff_page(pd):
    """한 페이지 비교. 반환 dict: 잉크 수·차이 수·덩어리 목록 + 그림용 마스크."""
    il = pd.il
    a = _binarize(pd.orig)
    b = pd.ren < 150
    k = max(3, int(round(il * 0.35))) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ad = cv2.dilate(a.astype(np.uint8), ker) > 0
    bd = cv2.dilate(b.astype(np.uint8), ker) > 0
    miss, extra = a & ~bd, b & ~ad
    miss, extra = _cancel_shifted_stems(a, b, miss, extra, il)
    # 가는 테두리 잔여(글꼴 굵기 차이)는 지운다
    k2 = max(2, int(round(il * 0.10)))
    op = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))
    miss = cv2.morphologyEx(miss.astype(np.uint8), cv2.MORPH_OPEN, op) > 0
    extra = cv2.morphologyEx(extra.astype(np.uint8), cv2.MORPH_OPEN, op) > 0
    outside = _outside_music(a, pd.staves, il)
    # [검증 3판] 글자 줄(가사·코드 이름)을 차이가 아니라 원본·편집 악보 '전체 잉크'에서 찾아 그 띠 안의 차이를
    # 모두 글자로 본다. 2판은 차이 조각에서 찾아, 글꼴이 달라 조금씩 어긋난 글자 조각(5개 미만)이 남아
    # 성가 20곡의 '덩어리'의 대부분이 글자였다.
    band = _text_bands(a, pd.staves, il) | _text_bands(b, pd.staves, il)
    unread = []
    for tb in pd.text_boxes:                       # 코드 이름(띄엄띄엄 있어 글자 줄로 안 잡힌다 — 글꼴만 다름)
        if len(tb) > 4:
            unread.append(tb[:4])
            continue
        x0, y0, x1, y1 = tb
        band[max(0, int(y0)):max(0, int(y1)), max(0, int(x0)):max(0, int(x1))] = True
    text_m = _find_text(miss, pd.staves, il) | (miss & (outside | band))
    text_r = _find_text(extra, pd.staves, il) | (extra & (outside | band))
    miss_m = miss & ~text_m
    extra = extra & ~text_r
    text = text_m | text_r
    union = (miss_m | extra).astype(np.uint8)
    km = max(3, int(round(il * 0.6))) | 1
    merged = cv2.dilate(union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (km, km)))
    n, lab, st, _c = _ccs(merged, 8)
    blobs = []
    # [v7.96] 붉은 덩어리 알아보기용: 원본 잉크에서 오선(가로로 긴 줄)을 뺀 것. 덩어리 자리는 차이 픽셀을 조금 불려서
    _kl = max(5, int(3 * il))
    _a8 = a.astype(np.uint8)
    a_nostaff = (_a8 - cv2.morphologyEx(_a8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (_kl, 1)))) > 0
    _b8 = b.astype(np.uint8)
    b_nostaff = (_b8 - cv2.morphologyEx(_b8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (_kl, 1)))) > 0
    lab_u = lab * union                                     # 실제 차이 픽셀에만 덩어리 번호
    k4_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.6 * il) + 1,) * 2)
    near_a, near_b = cv2.dilate(a_nostaff.astype(np.uint8), k4_) > 0, cv2.dilate(b_nostaff.astype(np.uint8), k4_) > 0
    head_x = 1e9                                            # 오선 왼쪽 끝
    for _l, top, _bot in pd.staves:
        r_ = a[max(0, int(round(top)) - 2):int(round(top)) + 3].any(axis=0)
        c_ = np.convolve(r_.astype(int), np.ones(int(5 * il), int), "valid")
        f_ = np.nonzero(c_ >= int(5 * il))[0]
        if len(f_):
            head_x = min(head_x, float(f_[0]))
    miss_cnt = np.bincount(lab_u[miss_m].ravel(), minlength=n)
    extra_cnt = np.bincount(lab_u[extra].ravel(), minlength=n)
    for j in range(1, n):
        mp, ep = int(miss_cnt[j]), int(extra_cnt[j])
        if mp + ep < 0.10 * il * il:
            continue
        x, y, bw, bh, _a = st[j]
        bw2, bh2 = max(1, bw - km + 1), max(1, bh - km + 1)   # 합치느라 불린 만큼 되돌린 크기
        # [검증 4판] 꼬리·머리 모양의 글꼴 차이(양쪽에 다 있고 아주 작은 것)는 인식 오류가 아니다 —
        # 전곡 검증 덩어리의 1/3(약 6,400개)이 8분음표 꼬리 곡선 차이였다
        if mp > 0 and ep > 0 and bw2 <= 1.3 * il and bh2 <= 1.7 * il and mp + ep < 0.45 * il * il:
            continue
        # [v10.90] 줄 머리 음자리표: 같은 음자리표를 글꼴만 다르게 그린 것(꼬리 끝·머리 끝이 0.3칸쯤 다름)은 인식 오류가 아니다.
        # 차이가 나는 잉크가 모두 상대편 잉크 바로 옆(0.6칸)에 있을 때만 — 다른 음자리표나 빠진 음자리표는 그대로 센다
        if mp > 0 and ep > 0 and bw2 <= 2.4 * il and bh2 <= 2.6 * il and head_x + 0.2 * il < x + bw / 2.0 < head_x + 4.0 * il \
                and any(top - 2.2 * il <= y + bh / 2.0 <= bot + 2.2 * il for _l, top, bot in pd.staves):
            Y_, X_ = slice(y, y + bh), slice(x, x + bw)
            me_ = lab_u[Y_, X_] == j
            if near_b[Y_, X_][me_ & miss_m[Y_, X_]].mean() > 0.9 and near_a[Y_, X_][me_ & extra[Y_, X_]].mean() > 0.9:
                continue
        # [v6.50] 선 기호의 길이 차이(쐐기·이음줄 끝이 원본보다 짧게 그려짐)는 빠진 기호가 아니다:
        # 원본에만 있는 납작한 조각인데, 바로 옆(1.5칸 안) 같은 높이에 편집 악보 잉크가 이어지면 건너뛴다
        if ep == 0 and bh2 <= 1.4 * il:
            pad_ = int(1.5 * il)
            ya_, yb_ = max(0, y), min(b.shape[0], y + bh)
            # [v9.98] 이어지는 잉크에서 오선은 뺀다 — 오선 바로 위의 숨표·이음줄이 '선 길이 차이'로 가려졌다.
            # 덩어리도 가로로 누운 조각이어야 선의 끝이다
            left_ = b_nostaff[ya_:yb_, max(0, x - pad_):x]
            right_ = b_nostaff[ya_:yb_, x + bw:min(b.shape[1], x + bw + pad_)]
            on_staff_ = any(top - 0.3 * il <= y + bh / 2.0 <= bot + 0.3 * il for _l, top, bot in pd.staves)
            if not on_staff_ and bw2 >= 1.6 * bh2 and bw2 <= 2.5 * il and (left_.sum() + right_.sum()) >= 0.3 * mp:
                continue
        # [v6.50] 음악 기호만: 원본 쪽 차이가 회색 잉크(회색 타원 속 글자·바탕 무늬)면 기호가 아니다
        # [v9.98] 단, 오선 안의 세로로 긴 회색 선은 마디선이다(교과서는 마디선을 회색으로 찍는다)
        bar_like_ = bh2 >= 2.5 * il and bw2 <= 1.6 * il and any(top - 0.6 * il <= y + bh / 2.0 <= bot + 0.6 * il for _l, top, bot in pd.staves)
        if mp > ep and not bar_like_:
            sub_o = pd.orig[y:y + bh, x:x + bw][(lab_u[y:y + bh, x:x + bw] == j) & miss_m[y:y + bh, x:x + bw]]
            if sub_o.size >= 8 and float(np.median(sub_o)) >= 75:
                continue
        cx, cy = x + bw / 2.0, y + bh / 2.0
        line, dist = None, 1e9
        for l_, top, bot in pd.staves:
            d = 0.0 if top <= cy <= bot else min(abs(cy - top), abs(cy - bot))
            if d < dist:
                line, dist = l_, d
        meas = None
        for num, sysno, x0, x1 in pd.boxes:
            if sysno == line and x0 <= cx <= x1:
                meas = num
                break
        # 종이 끝에서 잘려 인쇄된 줄의 반쪽 기호(성가 295번 3쪽 둘째 줄)는 원본 자체가 모자란 것이라 마디를 붙이지 않는다
        cut_ = x + bw > a.shape[1] - 5 * il and a[max(0, int(cy - 2 * il)):int(cy + 2 * il), -2:].any()
        if meas is None and line is not None and dist <= il and mp >= 2 * ep and not cut_:
            # [v9.74] 편집 악보의 마지막 마디선 오른쪽에 남은 원본 기호 — 마디 번호가 없어 '확인할 마디'에서
            # 빠졌다. 같은 줄에서 바로 왼쪽 마디의 것으로 본다
            left_ = [(x1, num) for num, sysno, _x0, x1 in pd.boxes if sysno == line and x1 < cx]
            if left_:
                meas = max(left_)[1]
        bt_ = _classify(bw2, bh2, mp, ep, il)
        ident, isc = "", ""
        if bt_ != "moved" and mp >= 2 * ep:          # [v7.96] 붉은 덩어리 = 미인식 — 무슨 기호인지 알아본다
            try:
                # 차이 픽셀에 닿는 원본 잉크 조각 '전체'(차이 픽셀만 보면 기호의 일부만 남아 엉뚱한 모양이 된다)
                pg_ = int(1.8 * il)
                X0_, Y0_ = max(0, x - pg_), max(0, y - pg_)
                X1_, Y1_ = min(a.shape[1], x + bw + pg_), min(a.shape[0], y + bh + pg_)
                win_ = a_nostaff[Y0_:Y1_, X0_:X1_].astype(np.uint8)
                seed_ = (lab_u[Y0_:Y1_, X0_:X1_] == j) & miss_m[Y0_:Y1_, X0_:X1_]
                nn_, ll_, _s_, _c_ = cv2.connectedComponentsWithStats(win_, connectivity=8)
                hit_ = np.unique(ll_[seed_ & (win_ > 0)])
                reg_ = np.isin(ll_, hit_[hit_ > 0])
                if not reg_.any():
                    reg_ = cv2.dilate(seed_.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
                ident, isc = _identify_red(win_ > 0, reg_, il, pd.staves)
            except Exception:
                ident, isc = "unknown", 0.0
        if unread and mp >= 2 * ep and (ident in ("", "unknown", "text") or float(isc or 0) < 0.75):
            ox0, oy0, ox1, oy1 = x + (km - 1) / 2.0, y + (km - 1) / 2.0, x + bw - (km - 1) / 2.0, y + bh - (km - 1) / 2.0
            area_ = max(1.0, (ox1 - ox0) * (oy1 - oy0))
            if any(max(0.0, min(ox1, u1) - max(ox0, u0)) * max(0.0, min(oy1, v1) - max(oy0, v0)) >= 0.5 * area_
                   for u0, v0, u1, v1 in unread):
                continue                           # 못 읽은 그림 글자
        blobs.append({"page": pd.page_no, "x": int(x), "y": int(y), "w": int(bw), "h": int(bh),
                      "miss": mp, "extra": ep, "type": bt_,
                      "measure": meas, "staff_dist": round(dist / il, 2), "ident": ident, "ident_score": isc})
    # [v7.70] '숨은 오류' 후보: 원본에만 있는 잉크(편집 악보 쪽이 절반도 안 됨)가 오선 위·가까이(1칸 안)에 있고,
    # 둘레의 오선 뺀 잉크 양이 원본과 편집 악보에서 다르면(자리만 다른 같은 기호가 아니면) — 박자는 맞아도 음표·쉼표·
    # 임시표·붙임줄·점이 빠진 마디를 찾는다(뭉게구름 6·12·13·17: Soundslice 비교로 드러남)
    kl_ = max(5, int(3 * il))

    def _nostaff(m_):
        u_ = m_.astype(np.uint8)
        return u_ - cv2.morphologyEx(u_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kl_, 1)))
    a_ns, b_ns = _nostaff(a), _nostaff(b)
    px_, py_ = int(round(1.0 * il)), int(round(1.6 * il))
    first_meas = min((num for num, _s, _a, _b in pd.boxes), default=None) if pd.page_no == 1 else None
    box_of = {num: (x0_, x1_) for num, _s, x0_, x1_ in pd.boxes}
    for bb in blobs:
        bb["suspect"] = False
        if bb["measure"] is None or bb["type"] == "moved" or bb["staff_dist"] > 1.0:
            continue
        # 오선 밖의 가로선(셈여림 쐐기·셋잇단 괄호)은 그리는 각도·길이만 다르다(아 목동아 2·4·6·8)
        if bb["type"] == "hline" and bb["staff_dist"] > 0:
            continue
        # 첫 마디 앞쪽(박자표 숫자 — 글꼴이 달라 모양이 다르다: 옹헤야·해주아리랑 1마디)
        if bb["measure"] == first_meas and bb["measure"] in box_of:
            x0_, x1_ = box_of[bb["measure"]]
            if bb["x"] + bb["w"] / 2.0 < x0_ + 0.3 * (x1_ - x0_):
                continue
        if bb["miss"] < 0.12 * il * il or bb["miss"] < 2 * bb["extra"]:
            continue
        X0, Y0 = max(0, bb["x"] - px_), max(0, bb["y"] - py_)
        X1, Y1 = bb["x"] + bb["w"] + px_, bb["y"] + bb["h"] + py_
        ao, bo = int(a_ns[Y0:Y1, X0:X1].sum()), int(b_ns[Y0:Y1, X0:X1].sum())
        if abs(ao - bo) < 0.5 * (bb["miss"] + bb["extra"]):
            continue
        bb["suspect"] = True
    ink_o, ink_r = int(a.sum()), int(b.sum())
    tpx = int((text & a).sum())                             # 글자 비율은 원본 잉크 기준
    return {"ink_orig": ink_o, "ink_ren": ink_r, "miss": int(miss_m.sum()), "extra": int(extra.sum()),
            "text": tpx, "blobs": blobs,
            "_masks": (a, b, miss_m, extra, text)}


_HIDDEN_MIN = {"breath": 0.93, "accent": 0.93, "staccatissimo": 0.95}      # 셈여림(dyn:…)은 0.9


def hidden_symbols(pd, masks, dyn_min=0.9):
    """[v9.98] '글자'로 여긴 띠 속에 홀로 찍힌 악상 기호(셈여림·숨표·악센트) 가운데 편집 악보에 없는 것 — 코드 이름·빠르기말 줄에 함께
    있어 차이에서 빠졌다(천개의 바람 mp, 산타 루치아 f). 글꼴 모양과 또렷이 닮고 옆에 글자가 붙어 있지 않은 것만.
    반환 [{x, y, w, h, key, score, mask}]"""
    from omr_bridge import brush
    a, b, _miss, _extra, text = masks
    il = pd.il
    ink = a.astype(np.uint8)
    ink = ink - cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(3 * il))), np.uint8))
    n, lab, st, _c = _ccs(ink, 8)
    drawn = cv2.dilate(b.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = []
    for j in range(1, n):
        x, y, w, h, ar = (int(v) for v in st[j])
        if not (0.5 * il <= h <= 3.0 * il and 0.4 * il <= w <= 4.5 * il):
            continue
        if min((max(top - y - h / 2.0, y + h / 2.0 - bot, 0.0) for _l, top, bot in pd.staves), default=1e9) > 5 * il:
            continue
        q = lab[y:y + h, x:x + w] == j
        if (drawn[y:y + h, x:x + w] & q).sum() > 0.45 * ar or (text[y:y + h, x:x + w] & q).sum() < 0.4 * ar:
            continue
        g = int(0.45 * il)
        near = set(np.unique(lab[max(0, y + int(0.2 * h)):y + int(0.8 * h), max(0, x - g):x + w + g])) - {0, j}
        if any(st[z][3] > 0.45 * il for z in near):
            continue                                       # 낱말의 한 글자
        sc = brush.match_templates(q, il)
        key = max(sc, key=sc.get) if sc else None
        if key is None or sc[key] < (dyn_min if key.startswith("dyn:") else _HIDDEN_MIN.get(key, 9.0)):
            continue
        out.append({"x": x, "y": y, "w": w, "h": h, "key": key, "score": round(float(sc[key]), 2), "mask": q})
    return out


def diff_full(pd):
    """diff_page + 글자 띠에 가려진 기호(빨강으로 바꾸고 차이 덩어리로 센다)."""
    res = diff_page(pd)
    a, b, miss, extra, text = res["_masks"]
    for q in hidden_symbols(pd, res["_masks"]):
        x, y, w, h = q["x"], q["y"], q["w"], q["h"]
        red = q["mask"] & text[y:y + h, x:x + w]
        text[y:y + h, x:x + w] &= ~q["mask"]
        miss[y:y + h, x:x + w] |= red
        cx, cy = x + w / 2.0, y + h / 2.0
        line = min(pd.staves, key=lambda s: max(s[1] - cy, cy - s[2], 0.0))
        d = max(line[1] - cy, cy - line[2], 0.0)
        ms = [(0 if x0 <= cx <= x1 else min(abs(cx - x0), abs(cx - x1)), num) for num, sysno, x0, x1 in pd.boxes if sysno == line[0]]
        meas = min(ms)[1] if ms else None
        res["blobs"] = [z for z in res["blobs"] if not (z["x"] >= x - 3 and z["y"] >= y - 3 and z["x"] + z["w"] <= x + w + 3
                                                        and z["y"] + z["h"] <= y + h + 3)]
        res["blobs"].append({"page": pd.page_no, "x": x, "y": y, "w": w, "h": h, "miss": int(red.sum()), "extra": 0, "type": "symbol",
                             "measure": meas, "staff_dist": round(d / pd.il, 2), "ident": "dyn" if q["key"].startswith("dyn:") else q["key"],
                             "ident_score": q["score"], "suspect": meas is not None})
        res["miss"] += int(red.sum())
    return res


def diff_image(masks):
    """차이 그림(BGR): 같은 잉크 회색, 원본에만 빨강, 편집 악보에만 파랑, 글자 연한 주황."""
    a, b, miss, extra, text = masks
    vis = np.full(a.shape + (3,), 255, np.uint8)
    vis[a | b] = (190, 190, 190)
    vis[text] = (150, 200, 255)
    vis[miss] = (0, 0, 230)
    vis[extra] = (230, 60, 0)
    return vis


def crop_triptych(pd, masks, blob, max_w=300):
    """조각 그림: 원본 | 편집 악보 | 차이 (덩어리 둘레 2.5칸 여유)."""
    il = pd.il
    h, w = pd.orig.shape
    m = int(2.5 * il)
    x0, y0 = max(0, blob["x"] - m), max(0, blob["y"] - m)
    x1, y1 = min(w, blob["x"] + blob["w"] + m), min(h, blob["y"] + blob["h"] + m)
    o = cv2.cvtColor(pd.orig[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    r = cv2.cvtColor(pd.ren[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    d = diff_image(tuple(mk[y0:y1, x0:x1] for mk in masks))
    sc = min(1.0, max_w / float(max(1, x1 - x0)), 260.0 / float(max(1, y1 - y0)))
    if sc < 1.0:
        sz = (max(1, int((x1 - x0) * sc)), max(1, int((y1 - y0) * sc)))
        o, r, d = (cv2.resize(v, sz, interpolation=cv2.INTER_AREA) for v in (o, r, d))
    gap = np.full((o.shape[0], 6, 3), 255, np.uint8)
    gap[:, 2:4] = (120, 120, 120)
    return np.hstack([o, gap, r, gap, d])


def _imwrite(path, img, params=None):
    """한글 경로에서도 저장되게(cv2.imwrite는 Windows 한글 경로에서 실패한다)."""
    ext = os.path.splitext(str(path))[1]
    ok, buf = cv2.imencode(ext, img, params or [])
    if ok:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
    return ok


# ------------------------------------------------------------------ 한 파일 검증
def verify_file(path, out_dir, rel_name, progress=None, crops_per_file=10, timeout_sec=900):
    """한 파일을 검증해 결과 dict를 돌려준다(그림은 out_dir에 저장). 실패해도 예외 대신 status='fail'."""
    from score import editing as ed
    out_dir = Path(out_dir)
    fid = file_id(path)
    t0 = time.time()
    from omr_bridge import audiveris_runner as _ar_
    _ar_.reset_events()
    item = {"id": fid, "file": rel_name, "status": "ok", "error": "", "verify_version": VERIFY_VERSION,
            "pages": 0, "measures": 0, "measures_ok": 0, "bad_measures": [], "suspect_measures": [],
            "ink_orig": 0, "ink_ren": 0, "miss": 0, "extra": 0, "text": 0, "blobs": [], "notes": []}
    def _fill(pages, score, notes):
        for k_ in ("ink_orig", "ink_ren", "miss", "extra", "text"):
            item[k_] = 0
        item["notes"] = [str(n) for n in notes][:8]
        try:                                               # [v7.40] 편집기에서 '원본 그대로'로 표시한 마디
            from omr_bridge import source_marks as _sm
            item["source_marks"] = _sm.apply(path, score)
        except Exception:
            item["source_marks"] = []
        try:                                               # [v10.04] 자리를 못 재서 관례대로 놓은 기호
            from omr_bridge import fallback_count as _fc
            fl_, ft_ = _fc.scan(score)
            item["fallback"] = {"list": fl_, "total": ft_}
        except Exception:
            traceback.print_exc()
            item["fallback"] = None
        v = ed.validate(score)
        item["measures"] = len(v)
        item["measures_ok"] = sum(1 for s in v.values() if s[0] in GOOD)
        item["bad_measures"] = sorted(k for k, s in v.items() if s[0] not in GOOD)
        try:                                               # [v7.10] 틀린 마디마다 까닭·후보 분류 코드
            from omr_bridge import misrec as _mr
            det = []
            for m_ in score.measures:
                st_ = (v.get(m_.number) or ("ok",))[0]
                if st_ in GOOD:
                    continue
                codes_, feat_ = _mr.classify_measure(score, m_, st_)
                det.append({"measure": m_.number, "status": st_, "diff": feat_["diff"], "cap": feat_["cap"],
                            "voices": feat_["voices"], "unexplained_heads": feat_["unexplained_heads"],
                            "codes": codes_, "explain": ed.explain_measure(score, m_, st_)})
            item["bad_detail"] = det
            item["song_codes"] = _mr.song_level_codes(det, len(v))
        except Exception:
            item["bad_detail"] = []
        try:                                               # [v11.0] 같은 이름의 정답 MusicXML이 있으면 음높이·시각·길이를 채점한다
            from omr_bridge import truth as _tr
            tf_ = _tr.find_truth(path)
            if tf_ is not None:
                from score.musicxml import score_to_element
                item["truth"] = _tr.grade(tf_, score_to_element(score))
        except Exception:
            traceback.print_exc()
        item["omr_file"] = getattr(score, "_omr_file", "") or ""      # [v9.61] 보내기용 zip에 담을 Audiveris 인식 파일
        item["pages"] = len(pages)
        (out_dir / "pages").mkdir(parents=True, exist_ok=True)
        (out_dir / "crops").mkdir(parents=True, exist_ok=True)
        all_blobs = []
        for pd in pages:
            res = diff_full(pd)
            for k in ("ink_orig", "ink_ren", "miss", "extra", "text"):
                item[k] += res[k]
            masks = res.pop("_masks")
            vis = diff_image(masks)
            try:                                           # [v9.98] 겹쳐 보기 PDF용 — 원본 해상도 그대로(팔레트 PNG)
                from omr_bridge import overlay as _ov
                (out_dir / "overlay").mkdir(parents=True, exist_ok=True)
                _ov.save_png(out_dir / "overlay" / f"{fid}_p{pd.page_no}.png", _ov.index_image(masks))
            except Exception:
                pass
            sc = min(1.0, 1500.0 / vis.shape[1])
            if sc < 1.0:
                vis = cv2.resize(vis, (int(vis.shape[1] * sc), int(vis.shape[0] * sc)), interpolation=cv2.INTER_AREA)
            _imwrite(out_dir / "pages" / f"{fid}_p{pd.page_no}.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 72])
            # 조각 그림: 큰 것부터, 유형이 고르게(한 유형이 다 차지하지 않게)
            by_type = {}
            for b in sorted(res["blobs"], key=lambda b: -(b["miss"] + b["extra"])):
                by_type.setdefault(b["type"], []).append(b)
            quota = max(4, crops_per_file // max(1, len(pages)))
            taken, rnd = [], 0
            # [v7.96] 미인식(붉은) 덩어리는 기호 종류마다 하나씩 먼저 — 무엇을 못 그렸는지 그림으로 보게
            seen_id = set()
            for b in sorted(res["blobs"], key=lambda b: -(b["miss"] + b["extra"])):
                if b.get("ident") and b["ident"] not in seen_id and len(taken) < quota:
                    seen_id.add(b["ident"])
                    taken.append(b)
            while len(taken) < quota and any(len(v_) > rnd for v_ in by_type.values()):
                for t in TYPE_ORDER:                       # 유형마다 큰 것부터 하나씩 돌아가며
                    if len(by_type.get(t, [])) > rnd and len(taken) < quota and \
                            not any(by_type[t][rnd] is q for q in taken):
                        taken.append(by_type[t][rnd])
                rnd += 1
            for i, b in enumerate(taken):
                name = f"{fid}_p{pd.page_no}_{i:02d}_{b['type']}.png"
                if _imwrite(out_dir / "crops" / name, crop_triptych(pd, masks, b)):
                    b["crop"] = name
            all_blobs += res["blobs"]
        try:
            from omr_bridge import misrec as _mr
            for b_ in all_blobs:
                b_["codes"] = " ".join(_mr.BLOB_CODES.get(b_.get("type"), [])[:3])
        except Exception:
            pass
        item["blobs"] = all_blobs
        # [v7.70] 숨은 오류 마디: 박자는 맞지만 원본에 있는 기호가 편집 악보에 없는 마디
        src_ = set(item.get("source_marks") or [])
        item["suspect_measures"] = sorted({b_["measure"] for b_ in all_blobs if b_.get("suspect")}
                                          - set(item["bad_measures"]) - src_)
        # [v7.81] 박은 틀려도 원본과 똑같이 그려진 마디 → '원본 박 오류 의심'(틀린 마디에서 뺌)
        try:
            sb_ = source_beat_measures(score, item["bad_measures"], {b_["measure"] for b_ in all_blobs})
        except Exception:
            sb_ = []
        item["source_beat"] = sb_
        if sb_:
            item["bad_measures"] = [n_ for n_ in item["bad_measures"] if n_ not in sb_]
            item["measures_ok"] += len(sb_)
            item["bad_detail"] = [d_ for d_ in item.get("bad_detail") or [] if d_["measure"] not in sb_]
            try:
                from omr_bridge import misrec as _mr
                item["song_codes"] = _mr.song_level_codes(item["bad_detail"], item["measures"])
            except Exception:
                pass
        return score

    try:
        pages, score, notes = load_pages(path, progress=progress, timeout_sec=timeout_sec)
        _fill(pages, score, notes)
        # [v7.80] 'AI로 다시 읽기'(일괄 검증 선택): 틀린 마디·확인할 마디를 AI에 읽혀 확인되는 것만 바꾸고 다시 비교
        if AI_BATCH["on"] and AI_BATCH["used"] < AI_BATCH["limit"] and (item["bad_measures"] or item["suspect_measures"]):
            targets = _ai_targets(score, item, pages)
            if targets:
                ai_log = []
                bad0, sus0 = list(item["bad_measures"]), list(item["suspect_measures"])
                pages2, score2, notes2 = load_pages(path, timeout_sec=timeout_sec, ai_targets=targets, ai_log=ai_log)
                item["ai"] = ai_log
                if any(r.get("result") == "changed" for r in ai_log):
                    blobs0 = list(item["blobs"])
                    item["blobs"] = []
                    _fill(pages2, score2, notes2)
                    # [v7.91] 바꾼 마디가 원본과 더 달라졌으면(잉크 차이 증가) 그 마디는 되돌린다 — 저장된 답을 다시 쓰므로 비용 없음
                    worse = _ai_worse(blobs0, item["blobs"], bad0, item["bad_measures"],
                                      {r["measure"] for r in ai_log if r.get("result") == "changed"})
                    if worse:
                        keep_t = [t for t in targets if t[0] not in worse]
                        for r in ai_log:
                            if r.get("result") == "changed" and r["measure"] in worse:
                                r["result"], r["why"] = "reverted", "바꾸면 원본과 더 달라져 되돌림 · " + r.get("why", "")
                        if any(r.get("result") == "changed" for r in ai_log):
                            pages2, score2, notes2 = load_pages(path, timeout_sec=timeout_sec, ai_targets=keep_t,
                                                                ai_log=[])
                        else:
                            pages2, score2, notes2 = pages, score, notes
                        item["blobs"] = []
                        _fill(pages2, score2, notes2)
                    item["ai_before"] = {"bad": bad0, "suspect": sus0}
    except Exception as ex:                                   # 인식 실패·시간 초과·알 수 없는 형식
        item["status"] = "fail"
        item["error"] = f"{type(ex).__name__}: {ex}"[:6000]        # Audiveris 기록 끝부분까지(원인 분석용)
        item["trace"] = traceback.format_exc()[-1500:]
    item["seconds"] = round(time.time() - t0, 1)
    item["aud_events"] = _ar_.events()[:12]                # [v6.82] Audiveris 단계 시간 초과·재시도 등
    item["jobs"] = _ar_.PARALLEL_JOBS
    return item


def scores_of(item):
    """점수(%) — miss: 원본 잉크 중 편집 악보에 없는 비율, extra: 편집 악보 잉크 중 원본에 없는 비율(글자 제외)."""
    io = max(1, item["ink_orig"] - item["text"])
    ir = max(1, item["ink_ren"])
    miss, extra = 100.0 * item["miss"] / io, 100.0 * item["extra"] / ir
    ok = 100.0 * item["measures_ok"] / max(1, item["measures"])
    return round(miss, 2), round(extra, 2), round(ok, 1)


# ------------------------------------------------------------------ 폴더 일괄
def _is_perfect(item):
    """[v6.80] 지난 검증에서 '완벽'했던 곡인가: 마디 검산 100%(틀린 마디 없음)이고
    [v6.81] 원본과 다른 기호 덩어리도 하나도 없음 — 박자와 무관한 기호(크레셴도·임시표·앞꾸밈음·이음줄 등)가
    빠지거나 더해진 곡도 다시 검증하도록. 글자(가사·코드·제목)는 덩어리로 세지 않으므로 기준에 들지 않는다."""
    return bool(item) and item.get("status") == "ok" and int(item.get("measures") or 0) > 0 \
        and not item.get("bad_measures") and int(item.get("measures_ok") or 0) == int(item.get("measures") or 0) \
        and not item.get("blobs")


def count_perfect(folder, out_dir=None, limit=0):
    """[v6.80] 지난 검증 결과(items/)에서 완벽했던(_is_perfect) 곡 수 — '100% 곡 빼고' 선택지에 보여 준다.
    반환: (100% 곡 수, 지난 결과가 있는 곡 수, 고른 곡 수)."""
    folder = Path(folder)
    out_dir = Path(out_dir) if out_dir else folder / "_sprouty_verify"
    files = pick_sample(find_scores(folder, out_dir), limit)
    n_ok = n_prev = 0
    for p in files:
        ip = out_dir / "items" / f"{file_id(p)}.json"
        if not ip.exists():
            continue
        try:
            with open(ip, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            continue
        n_prev += 1
        n_ok += 1 if _is_perfect(old) else 0
    return n_ok, n_prev, len(files)


def count_resumable(folder, app_version, out_dir=None, limit=0):
    """[v7.20] 같은 버전으로 이미 끝난(정상) 곡 수 — 이 곡들은 '이어서 하기'에서 건너뛴다.
    전에는 묻지 않고 건너뛰어, '전체'를 골라도 진행 막대가 반쯤에서 시작했다."""
    folder = Path(folder)
    out_dir = Path(out_dir) if out_dir else folder / "_sprouty_verify"
    n = 0
    for p in pick_sample(find_scores(folder, out_dir), limit):
        ip = out_dir / "items" / f"{file_id(p)}.json"
        if not ip.exists():
            continue
        try:
            with open(ip, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            continue
        if old.get("verify_version") == VERIFY_VERSION and old.get("app_version") == app_version \
                and old.get("status") == "ok" and not old.get("carried_from"):
            n += 1
    return n


def _timeout_item(path, rel, w, secs, jobs):
    """[v11.01] 우리 처리가 한도를 넘긴 곡: 어느 줄을 돌고 있었는지 남긴다"""
    return {"id": file_id(path), "file": rel, "status": "fail", "verify_version": VERIFY_VERSION,
            "error": f"SongTimeout: 이 곡의 처리가 {int(w.limit // 60)}분을 넘어 건너뛰었습니다.\n{w.where}"[:6000], "trace": w.where[-1500:],
            "pages": 0, "measures": 0, "measures_ok": 0, "bad_measures": [], "suspect_measures": [], "ink_orig": 0, "ink_ren": 0,
            "miss": 0, "extra": 0, "text": 0, "blobs": [], "notes": [], "seconds": round(secs, 1), "aud_events": ["song_timeout"], "jobs": jobs}


def _fmt_secs(sec):
    sec = int(round(sec or 0))
    h, r = divmod(sec, 3600)
    m_, s_ = divmod(r, 60)
    return (f"{h}시간 " if h else "") + (f"{m_}분 " if (h or m_) else "") + f"{s_}초"


def run_batch(folder, out_dir=None, limit=0, progress=None, cancelled=None, crops_per_file=10, app_version="",
              jobs=0, skip_perfect=False, redo=False, ai_reread=False, ai_limit=30):
    """폴더를 일괄 검증한다. progress(i, n, 파일 이름, 단계 글) / cancelled() → True면 멈춤.
    끝난 파일은 items/에 저장해 두고 다시 돌릴 때 건너뛴다. 반환: 결과 요약 dict.
    [v6.80] skip_perfect=True면 지난 검증(다른 버전이어도)에서 마디 검산 100%였던 곡은 다시 돌리지 않고 지난 결과를
    그대로 보고서에 넣는다(carried_from = 그 결과의 버전) — 문제 곡만 빠르게 다시 볼 때.
    [v7.20] redo=True면 같은 버전으로 이미 끝난 곡도 처음부터 다시 검증한다(이어서 하지 않음).
    걸린 시간(실제 시계 시간)·새로 검증한 곡 수·건너뛴 곡 수를 summary.json·보고서·runs.csv에 남긴다."""
    t_start = time.time()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    from omr_bridge import ai_text as _ai
    _ai.no_requests = True          # [v6.00] 일괄 검증은 AI에 새로 묻지 않는다(저장분만) — 수백 곡 비용 방지
    # [v7.80] 단, 'AI로 다시 읽기'를 고르면 틀린·확인할 마디만 ai_limit 마디까지 묻는다(쓴 토큰·비용을 보고서에)
    AI_BATCH.update(on=bool(ai_reread) and bool(_ai.api_key()), limit=max(0, int(ai_limit or 0)), used=0)
    _ai.usage_reset()
    folder = Path(folder)
    out_dir = Path(out_dir) if out_dir else folder / "_sprouty_verify"
    (out_dir / "items").mkdir(parents=True, exist_ok=True)
    files = pick_sample(find_scores(folder, out_dir), limit)
    # [v6.60] 여러 곡을 함께: Audiveris(자바) 실행만 동시에 여러 개, 파이썬 처리는 차례대로(audiveris_runner 참고).
    # jobs=0이면 PC에 맞춰 정한다(코어 절반·남은 메모리 2.5GB당 하나·많아야 8), 1이면 예전처럼 한 곡씩.
    from omr_bridge import audiveris_runner as _ar
    from concurrent.futures import ThreadPoolExecutor
    jobs = int(jobs) if jobs and int(jobs) > 0 else _ar.auto_jobs()
    results = [None] * len(files)
    todo = []
    for i, p in enumerate(files):
        rel = str(p.relative_to(folder)).replace("\\", "/")
        fid = file_id(p)
        ip = out_dir / "items" / f"{fid}.json"
        if ip.exists():
            try:
                with open(ip, encoding="utf-8") as f:
                    old = json.load(f)
                if not redo and old.get("verify_version") == VERIFY_VERSION \
                        and old.get("app_version") == app_version and old.get("status") == "ok" \
                        and not old.get("carried_from"):
                    old["_resumed"] = True
                    results[i] = old
                elif skip_perfect and _is_perfect(old):
                    old["carried_from"] = old.get("carried_from") or old.get("app_version") or "?"
                    results[i] = old
            except (OSError, ValueError):
                pass
        if results[i] is None:
            todo.append((i, p, rel, ip))
    done_n = [len(files) - len(todo)]
    jobs = max(1, min(jobs, len(todo) or 1))
    prev_jobs = _ar.PARALLEL_JOBS
    _ar.PARALLEL_JOBS = jobs

    def _one(job):
        i, p, rel, ip = job
        if cancelled and cancelled():
            return
        with _ar.worker_turn():
            if cancelled and cancelled():
                return
            if progress:
                progress(done_n[0], len(files), rel, f"동시 {jobs}곡" if jobs > 1 else "")
            from omr_bridge.watchdog import Watch, SongTimeout
            t1 = time.time()
            tick = (lambda sec, _r=rel: progress(done_n[0], len(files), _r, f"{int(sec // 60)}분째 처리 중")) if progress else None
            w = Watch(on_tick=lambda sec: tick(sec) if tick and sec > 600 else None, held=_ar.turn_held())
            try:
                with w:
                    item = verify_file(p, out_dir, rel, crops_per_file=crops_per_file,
                                       progress=(lambda s_, _r=rel: progress(done_n[0], len(files), _r, s_))
                                       if (progress and jobs == 1) else None)
            except SongTimeout:                                # [v11.01] 이 곡만 실패로 적고 다음 곡으로
                item = _timeout_item(p, rel, w, time.time() - t1, jobs)
            item["app_version"] = app_version
            with open(ip, "w", encoding="utf-8") as f:
                json.dump(item, f, ensure_ascii=False)
            results[i] = item
            done_n[0] += 1
            if progress:
                progress(done_n[0], len(files), rel, "완료")

    try:
        if jobs == 1:
            for job in todo:
                _one(job)
        else:
            with ThreadPoolExecutor(max_workers=jobs) as ex:
                list(ex.map(_one, todo))
    finally:
        _ar.PARALLEL_JOBS = prev_jobs
    items = [r for r in results if r is not None]
    run_secs = [it.get("seconds") or 0 for it in items if not it.get("_resumed") and not it.get("carried_from")]
    n_resumed = sum(1 for it in items if it.pop("_resumed", False))
    n_carried = sum(1 for it in items if it.get("carried_from"))
    timing = {"started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
              "wall_seconds": round(time.time() - t_start, 1), "jobs": jobs,
              "files_run": len(items) - n_resumed - n_carried, "files_resumed": n_resumed,
              "mode": "redo" if redo else ("skip_perfect" if skip_perfect else "all"),
              "cancelled": bool(cancelled and cancelled()),
              "seconds_per_song_median": round(float(np.median(run_secs)), 1) if run_secs else None}
    if ai_reread:                                          # [v7.80] AI로 다시 읽기 결과·비용
        u = _ai.usage_snapshot()
        logs = [r for it in items for r in (it.get("ai") or [])
                if not it.get("carried_from")]
        timing.update(ai_on=AI_BATCH["on"], ai_limit=AI_BATCH["limit"], ai_model=_ai.model_id(),
                      ai_requests=u["requests"], ai_input_tokens=u["input_tokens"],
                      ai_output_tokens=u["output_tokens"], ai_cost_usd=round(u["cost_usd"], 4),
                      ai_cached=sum(1 for r in logs if r.get("cached")),
                      ai_changed=sum(1 for r in logs if r.get("result") == "changed"),
                      ai_same=sum(1 for r in logs if r.get("result") == "same"),
                      ai_rejected=sum(1 for r in logs if r.get("result") in ("rejected", "empty")),
                      ai_reverted=sum(1 for r in logs if r.get("result") == "reverted"),
                      ai_errors=sum(1 for r in logs if r.get("result") == "error"))
    AI_BATCH["on"] = False
    if progress:
        progress(len(items), len(files), "", "보고서 만드는 중")
    return write_reports(out_dir, items, folder, app_version, total=len(files), timing=timing)


def is_ghost(b):
    """[v10.41] 원본에는 없는데 우리가 그린 덩어리 — 빠뜨림·어긋남과 달리 언제나 우리 쪽 잘못이라 따로 센다."""
    return int(b.get("miss") or 0) < 0.1 * int(b.get("extra") or 0)


def _truth_summary(items):
    """정답이 있는 곡들의 점수(음 수로 무게를 준 평균). 없으면 None"""
    ts = [it["truth"] for it in items if it.get("truth")]
    if not ts:
        return None
    n = sum(t["notes"] for t in ts) or 1
    return {"songs": len(ts), "notes": n, "measures": sum(t["measures"] for t in ts), "perfect": sum(t["perfect"] for t in ts),
            **{k: round(sum(t[k] * t["notes"] for t in ts) / n, 2) for k in ("pitch", "onset", "full")}}


def write_reports(out_dir, items, folder="", app_version="", total=None, timing=None):
    out_dir = Path(out_dir)
    rows = []
    for it in items:
        miss, extra, ok = scores_of(it) if it["status"] == "ok" else (None, None, None)
        counts = {t: 0 for t in TYPE_ORDER}
        for b in it["blobs"]:
            counts[b["type"]] = counts.get(b["type"], 0) + 1
        rows.append({"file": it["file"], "status": it["status"], "pages": it["pages"], "measures": it["measures"],
                     "measures_ok_pct": ok, "miss_pct": miss, "extra_pct": extra,
                     "diff_score": None if miss is None else round(miss + extra, 2),
                     "text_pct": None if miss is None else round(100.0 * it["text"] / max(1, it["ink_orig"]), 1),
                     "blobs": len(it["blobs"]), **{f"n_{t}": counts[t] for t in TYPE_ORDER},
                     "bad_measures": " ".join(str(m) for m in it["bad_measures"][:40]),
                     "source_marks": " ".join(str(m) for m in (it.get("source_marks") or [])),   # [v7.40]
                     "suspect_measures": " ".join(str(m) for m in (it.get("suspect_measures") or [])[:60]),  # [v7.70]
                     "source_beat": " ".join(str(m) for m in (it.get("source_beat") or [])),     # [v7.81] 원본 박 오류 의심
                     "ai_changed": " ".join(str(r["measure"]) for r in (it.get("ai") or [])
                                            if r.get("result") == "changed"),                  # [v7.80]
                     "n_fallback": len((it.get("fallback") or {}).get("list") or []) if it.get("fallback") else "",   # [v10.04]
                     "n_ghost": sum(1 for b in it["blobs"] if is_ghost(b)),                      # [v10.41] 원본에 없는 것을 그린 곳
                     **{f"truth_{k}": (it.get("truth") or {}).get(k, "") for k in ("pitch", "onset", "full", "notes", "measures", "perfect")},   # [v11.0]
                     "truth_bad": " ".join(str(a) for a, _b in ((it.get("truth") or {}).get("bad") or [])[:60]),
                     "seconds": it.get("seconds"),
                     "carried_from": it.get("carried_from") or "",
                     "aud_events": " ".join(it.get("aud_events") or []),
                     "jobs": it.get("jobs", ""),
                     "error": (it.get("error", "") or "").split("\n")[0][:200], "id": it["id"]})
    rows.sort(key=lambda r: (r["status"] == "ok", -(r["diff_score"] or 0)))
    cols = list(rows[0].keys()) if rows else ["file"]
    if any((it.get("truth") or {}).get("diff") for it in items):      # [v11.10] 정답과 다른 마디: 빠진 음·더한 음(시작:음/길이, 4분음표 = 1)
        with open(out_dir / "truth_diff.csv", "w", encoding="utf-8-sig", newline="") as f:
            w_ = csv.writer(f)
            w_.writerow(["file", "measure", "our_measure", "missing", "extra"])
            for it in items:
                for a_, b_, x_, y_ in (it.get("truth") or {}).get("diff") or []:
                    w_.writerow([it["file"], a_, b_ or "", x_, y_])
    with open(out_dir / "summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    # [v7.10] 틀린 마디 목록(까닭·후보 분류 코드) — docs/오인식_분류표.md의 코드
    cause_counts = {}
    with open(out_dir / "causes.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "id", "measure", "status", "diff", "cap", "voices",
                                          "unexplained_heads", "codes", "song_codes", "explain"], extrasaction="ignore")
        w.writeheader()
        for it in items:
            for d_ in it.get("bad_detail") or []:
                w.writerow({**d_, "codes": " ".join(d_.get("codes") or []), "file": it["file"], "id": it["id"],
                            "song_codes": " ".join(it.get("song_codes") or [])})
                c0 = (d_.get("codes") or ["?"])[0]
                cause_counts[c0] = cause_counts.get(c0, 0) + 1
    bcols = ["file", "id", "page", "measure", "type", "codes", "x", "y", "w", "h", "miss", "extra", "staff_dist", "suspect", "crop",
             "ident", "ident_name", "ident_score"]
    with open(out_dir / "blobs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=bcols, extrasaction="ignore")
        w.writeheader()
        for it in items:
            for b in it["blobs"]:
                w.writerow({**b, "file": it["file"], "id": it["id"],
                            "ident_name": IDENT_NAMES.get(b.get("ident") or "", "")})
    # [v7.96] 미인식 기호(붉은 덩어리)만 따로 — 무슨 기호인지(알아본 것)와 모르는 것
    red_counts = {}
    with open(out_dir / "unrecognized.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "id", "page", "measure", "ident", "ident_name", "ident_score",
                                          "type", "x", "y", "w", "h", "miss", "extra", "suspect", "crop"],
                           extrasaction="ignore")
        w.writeheader()
        for it in items:
            for b in it["blobs"]:
                if not b.get("ident"):
                    continue
                red_counts[b["ident"]] = red_counts.get(b["ident"], 0) + 1
                w.writerow({**b, "file": it["file"], "id": it["id"], "ident_name": IDENT_NAMES.get(b["ident"], "")})
    from omr_bridge import fallback_count as _fc                # [v10.04] 기본 자리로 그린 기호 — 종류별·마디별
    with open(out_dir / "fallback.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "id", "measure", "kind", "kind_name", "count"])
        w.writeheader()
        for it in items:
            c_ = {}
            for q in (it.get("fallback") or {}).get("list") or []:
                c_[(q["measure"], q["kind"])] = c_.get((q["measure"], q["kind"]), 0) + 1
            for (m_, k_), n_ in sorted(c_.items(), key=lambda t: (t[0][0] or 0, t[0][1])):
                w.writerow({"file": it["file"], "id": it["id"], "measure": m_, "kind": k_, "kind_name": _fc.LABELS[k_], "count": n_})
    ok_rows = [r for r in rows if r["status"] == "ok"]
    summary = {"folder": str(folder), "app_version": app_version, "verify_version": VERIFY_VERSION,
               "when": time.strftime("%Y-%m-%d %H:%M"), "files_total": total if total is not None else len(items),
               "files_done": len(items), "files_ok": len(ok_rows), "files_fail": len(rows) - len(ok_rows),
               "files_carried": sum(1 for it in items if it.get("carried_from")),
               "files_aud_events": sum(1 for it in items if it.get("aud_events") and not it.get("carried_from")),
               "avg_miss_pct": round(float(np.mean([r["miss_pct"] for r in ok_rows])), 2) if ok_rows else None,
               "avg_extra_pct": round(float(np.mean([r["extra_pct"] for r in ok_rows])), 2) if ok_rows else None,
               "avg_measures_ok_pct": round(float(np.mean([r["measures_ok_pct"] for r in ok_rows])), 1)
               if ok_rows else None,
               "type_counts": {t: sum(r[f"n_{t}"] for r in rows) for t in TYPE_ORDER},
               "cause_counts": dict(sorted(cause_counts.items(), key=lambda kv: -kv[1])),
               "seconds_total": round(sum((it.get("seconds") or 0) for it in items), 1),
               "ghosts": sum(r["n_ghost"] for r in rows),               # [v10.41]
               "truth": _truth_summary(items),                          # [v11.0] 정답 파일과 견준 점수
               "measures_source": sum(len(it.get("source_marks") or []) for it in items),     # [v7.40] 원본 그대로
               "measures_suspect": sum(len(it.get("suspect_measures") or []) for it in items),  # [v7.70] 숨은 오류 후보
               "measures_source_beat": sum(len(it.get("source_beat") or []) for it in items),  # [v7.81] 원본 박 오류 의심
               "unrecognized": {IDENT_NAMES.get(k, k) + f" ({k})": v
                                for k, v in sorted(red_counts.items(), key=lambda kv: -kv[1])},   # [v7.96] 미인식 기호
               "fallback": _fc.summarize(items),                        # [v10.04] {종류: {n, total, songs}}
               "env": _env_info()}
    try:                                                       # [v7.80] AI로 다시 읽은 마디마다 결과
        ai_rows = [dict(r, file=it["file"]) for it in items if not it.get("carried_from") for r in (it.get("ai") or [])]
        if ai_rows:
            with open(out_dir / "ai_log.csv", "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["file", "measure", "staff", "target", "result", "why", "cached",
                                                  "confirmed", "total"], extrasaction="ignore")
                w.writeheader()
                w.writerows(ai_rows)
    except OSError:
        pass
    if timing:
        # [v7.20] 실제로 걸린 시간(동시 검증이면 곡별 초의 합보다 훨씬 짧다)
        summary.update(timing)
        summary["wall_text"] = _fmt_secs(timing.get("wall_seconds"))
        _append_run_log(out_dir, summary)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    _write_html(out_dir, rows, items, summary)
    summary["zip"] = str(make_send_zip(out_dir, items, summary))
    summary["out_dir"] = str(out_dir)
    return summary


def _append_run_log(out_dir, s):
    """[v7.20] 이 폴더에서 돌린 일괄 검증 기록(한 줄씩 쌓임) — 버전·걸린 시간 비교용."""
    cols = ["started", "finished", "app_version", "mode", "jobs", "files_total", "files_run", "files_resumed",
            "files_carried", "files_fail", "wall_seconds", "wall_text", "seconds_per_song_median",
            "avg_measures_ok_pct", "cancelled", "ai_model", "ai_limit", "ai_requests", "ai_cached", "ai_changed",
            "ai_same", "ai_rejected", "ai_errors", "ai_input_tokens", "ai_output_tokens", "ai_cost_usd", "ai_reverted"]
    p = Path(out_dir) / "runs.csv"
    new = not p.exists()
    try:
        with open(p, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({c: s.get(c, "") for c in cols})
    except OSError:
        pass


def _env_info():
    """실행 환경(실패 원인을 가릴 때 쓴다): OS·메모리·Audiveris 위치."""
    import platform
    info = {"platform": platform.platform(), "python": platform.python_version(), "cpu": os.cpu_count()}
    try:
        from omr_bridge import audiveris_runner as ar
        info["ram_total_free_mb"] = ar._total_ram_mb()
        info["audiveris"] = str(ar.find_audiveris_bin())
        info["java_tool_options"] = ar.jvm_env({}).get("JAVA_TOOL_OPTIONS")
    except Exception as ex:
        info["audiveris_error"] = str(ex)[:200]
    try:                                   # [v4.30] 글자 인식 도구 유무 — PC마다 코드 이름 결과가 달라지는 까닭을 가린다
        from omr_bridge import ocr_data
        st = ocr_data.status()
        info["tesseract"] = {"installed": bool(st["engine"]), "chords": st["chords"], "kor": st["kor"]}
    except Exception:
        pass
    return info


def _write_html(out_dir, rows, items, summary):
    import html as _h
    by_id = {it["id"]: it for it in items}
    s = summary
    parts = ["<!doctype html><html lang='ko'><meta charset='utf-8'><title>콩나물지기 일괄 검증</title>",
             "<style>body{font-family:'Malgun Gothic',sans-serif;margin:20px;color:#222}"
             "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:3px 7px;"
             "text-align:right}td.l,th.l{text-align:left}tr.fail td{background:#fde}"
             "h2{margin-top:34px;border-top:2px solid #888;padding-top:10px;font-size:16px}"
             "img{max-width:100%;border:1px solid #ddd;margin:4px 0}.c img{max-height:170px;margin:3px}"
             ".k{color:#666;font-size:12px}</style>",
             f"<h1>콩나물지기 일괄 검증 — v{_h.escape(s['app_version'])}</h1>",
             f"<p>{_h.escape(s['when'])} · 파일 {s['files_done']}개(정상 {s['files_ok']}, 실패 {s['files_fail']}) · "
             f"원본에만 평균 {s['avg_miss_pct']}% · 편집 악보에만 평균 {s['avg_extra_pct']}% · "
             f"마디 검산 통과 평균 {s['avg_measures_ok_pct']}%</p>",
             (f"<p><b>원본에 없는 것을 그린 곳 {s['ghosts']}군데</b>" + (" — 많은 곡: " + " · ".join(
                 f"{_h.escape(r['file'])} {r['n_ghost']}" for r in sorted(rows, key=lambda r: -r["n_ghost"])[:5] if r["n_ghost"]) if s["ghosts"] else "") + "</p>"),
             (f"<p><b>정답과 견준 점수</b>({s['truth']['songs']}곡, {s['truth']['notes']:,}음) — 음높이 <b>{s['truth']['pitch']}%</b> · "
              f"시작 시각까지 <b>{s['truth']['onset']}%</b> · 길이까지 <b>{s['truth']['full']}%</b> · 모든 음이 맞은 마디 "
              f"{s['truth']['perfect']}/{s['truth']['measures']}</p>" if s.get("truth") else ""),
             (f"<p><b>걸린 시간 {_h.escape(s['wall_text'])}</b> ({_h.escape(s.get('started', ''))} ~ "
              f"{_h.escape(s.get('finished', '')[11:])}, 동시 {s.get('jobs')}곡) · 새로 검증 {s.get('files_run')}곡"
              + (f" · 같은 버전으로 이미 끝나 건너뜀 {s['files_resumed']}곡" if s.get("files_resumed") else "")
              + (f" · 곡당 중간값 {s['seconds_per_song_median']}초" if s.get("seconds_per_song_median") else "")
              + ("" if not s.get("cancelled") else " · <b>중간에 멈춤</b>") + "</p>"
              if s.get("wall_text") else ""),
             (f"<p class='k'>지난 검증에서 완벽했던(마디 검산 100%·다른 기호 없음) {s['files_carried']}곡은 다시 돌리지 않고 지난 결과를 그대로 "
              f"넣었습니다(표의 파일 이름 뒤 '지난 결과 v…').</p>" if s.get("files_carried") else ""),
             "<p class='k'>빨강 = 원본에만 있음(빠뜨림) · 파랑 = 편집 악보에만 있음(잘못 읽음·위치 다름) · "
             "연한 주황 = 글자(점수에서 뺌) · 회색 = 같음. 표는 차이가 큰 순서.</p>",
             "<table><tr><th class='l'>파일</th><th>쪽</th><th>마디</th><th>검산 통과%</th><th>원본에만%</th>"
             "<th>편집에만%</th><th>글자%</th><th>차이 덩어리</th>" +
             "".join(f"<th title='{_h.escape(TYPE_LABELS[t])}'>{t}</th>" for t in TYPE_ORDER) + "<th>초</th></tr>"]
    for r in rows:
        if r["status"] != "ok":
            parts.append(f"<tr class='fail'><td class='l'>{_h.escape(r['file'])}</td>"
                         f"<td class='l' colspan='{8 + len(TYPE_ORDER)}'>실패: {_h.escape(r['error'])}</td></tr>")
            continue
        _cf = (f" <span class='k'>(지난 결과 v{_h.escape(str(r['carried_from']))})</span>"
               if r.get("carried_from") else "")
        parts.append(f"<tr><td class='l'><a href='#f{r['id']}'>{_h.escape(r['file'])}</a>{_cf}</td><td>{r['pages']}</td>"
                     f"<td>{r['measures']}</td><td>{r['measures_ok_pct']}</td><td>{r['miss_pct']}</td>"
                     f"<td>{r['extra_pct']}</td><td>{r['text_pct']}</td><td>{r['blobs']}</td>" +
                     "".join(f"<td>{r['n_' + t]}</td>" for t in TYPE_ORDER) + f"<td>{r['seconds']}</td></tr>")
    parts.append("</table><p class='k'>유형: " + " · ".join(
        f"<b>{t}</b> {_h.escape(TYPE_LABELS[t])}" for t in TYPE_ORDER) + "</p>")
    if summary.get("unrecognized"):                   # [v7.96] 미인식 기호(붉은 덩어리) — unrecognized.csv
        parts.append("<p class='k'><b>미인식 기호</b>(원본에만 있는 잉크): " + " · ".join(
            f"{_h.escape(k)} {v}" for k, v in summary["unrecognized"].items()) + "</p>")
    fb = summary.get("fallback") or {}                 # [v10.04]
    if fb:
        from omr_bridge import fallback_count as _fc
        n_, t_ = sum(v["n"] for v in fb.values()), sum(v["total"] for v in fb.values())
        parts.append(f"<h3>기본 자리로 그린 기호 — {n_:,}개 / 전체 {t_:,}개 ({100.0 * n_ / max(1, t_):.1f}%)</h3>"
                     "<p class='k'>원본에서 자리를 재지 못해 악보 관례대로 놓은 기호입니다. 틀렸다는 뜻은 아니지만, 비율이 높은 종류일수록 새 악보에서 "
                     "어긋나기 쉽습니다. 마디별 목록은 fallback.csv에 있습니다.</p>"
                     "<table><tr><th class='l'>종류</th><th>기본 자리</th><th>전체</th><th>비율%</th><th>곡 수</th></tr>" + "".join(
                         f"<tr><td class='l'>{_h.escape(_fc.LABELS.get(k, k))}</td><td>{v['n']}</td><td>{v['total']}</td>"
                         f"<td>{100.0 * v['n'] / max(1, v['total']):.1f}</td><td>{v['songs']}</td></tr>" for k, v in fb.items() if v["total"]) + "</table>")
    for r in rows:
        if r["status"] != "ok":
            continue
        it = by_id[r["id"]]
        parts.append(f"<h2 id='f{r['id']}'>{_h.escape(r['file'])} — 원본에만 {r['miss_pct']}% · 편집에만 "
                     f"{r['extra_pct']}% · 검산 통과 {r['measures_ok_pct']}%"
                     + (f" · 오류 마디 {_h.escape(r['bad_measures'])}" if r["bad_measures"] else "")
                     + (f" · 확인할 마디 {_h.escape(r['suspect_measures'])}" if r.get("suspect_measures") else "")
                     + (f" · 원본 박 오류 의심 {_h.escape(r['source_beat'])}" if r.get("source_beat") else "")
                     + "</h2>")
        crops = [b for b in it["blobs"] if b.get("crop")]
        if crops:
            parts.append("<div class='c'>" + "".join(
                f"<img loading='lazy' src='crops/{b['crop']}' title='{b['type']} · {b['page']}쪽 "
                f"{'' if b['measure'] is None else str(b['measure']) + '마디'}'>" for b in crops) + "</div>")
        for p in range(1, it["pages"] + 1):
            parts.append(f"<img loading='lazy' src='pages/{r['id']}_p{p}.jpg'>")
    with open(out_dir / "index.html", "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def make_send_zip(out_dir, items, summary, per_type=70, per_file=2, max_mb=14):
    """보내기용 zip: 점수표·덩어리 목록 + 유형별로 고른 조각 그림. 악보 전체 그림은 넣지 않는다."""
    out_dir = Path(out_dir)
    chosen = {}
    pool = []
    for it in items:
        mine = sorted((b for b in it["blobs"] if b.get("crop")), key=lambda b: -(b["miss"] + b["extra"]))
        for b in mine[:per_file]:
            chosen[b["crop"]] = (it, b)
        pool += [(it, b) for b in mine]
    for t in TYPE_ORDER:
        got = sum(1 for _it, b in chosen.values() if b["type"] == t)
        cand = [x for x in pool if x[1]["type"] == t and x[1]["crop"] not in chosen]
        cand.sort(key=lambda x: -(x[1]["miss"] + x[1]["extra"]))
        if len(cand) > per_type:                      # 큰 것 절반 + 고르게 뽑은 것 절반
            half = per_type // 2
            rest = cand[half:]
            step = len(rest) / float(per_type - half)
            cand = cand[:half] + [rest[int(i * step)] for i in range(per_type - half)]
        for it, b in cand[:max(0, per_type - got)]:
            chosen[b["crop"]] = (it, b)
    # [v7.96] 미인식 기호 조각: 알아본 기호 종류마다 최대 30개(모르는 기호는 60개)
    by_id = {}
    for it, b in pool:
        if b.get("ident") and b["crop"] not in chosen:
            by_id.setdefault(b["ident"], []).append((it, b))
    for k_, lst in by_id.items():
        lim = 60 if k_ == "unknown" else 30
        for it, b in lst[:lim]:
            chosen[b["crop"]] = (it, b)
    zp = out_dir / f"sprouty_verify_send_{time.strftime('%Y%m%d_%H%M')}.zip"
    budget = max_mb * 1024 * 1024
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("summary.csv", "blobs.csv", "summary.json", "causes.csv", "runs.csv", "ai_log.csv",
                     "unrecognized.csv", "fallback.csv", "truth_diff.csv"):
            if (out_dir / name).exists():
                z.write(out_dir / name, name)
        fails = [{"file": it["file"], "error": it.get("error"), "trace": it.get("trace")}
                 for it in items if it["status"] != "ok"]
        z.writestr("failures.json", json.dumps(fails, ensure_ascii=False, indent=1))
        index = []
        used = 0
        # [검증 4판] 유형을 돌아가며 담는다(예전엔 유형 이름 순이라 용량이 차면 symbol·vline 조각이 통째로 빠졌다)
        per = {}
        for crop, (it, b) in sorted(chosen.items(), key=lambda kv: -(kv[1][1]["miss"] + kv[1][1]["extra"])):
            per.setdefault(b["type"], []).append((crop, (it, b)))
        order, k = [], 0
        while any(len(v) > k for v in per.values()):
            order += [v[k] for t, v in sorted(per.items()) if len(v) > k]
            k += 1
        for crop, (it, b) in order:
            fp = out_dir / "crops" / crop
            if not fp.exists():
                continue
            sz = fp.stat().st_size
            if used + sz > budget:
                continue
            used += sz
            sub_ = f"red_{b['ident']}" if b.get("ident") else b["type"]      # [v7.96] 미인식은 기호 종류별 폴더
            z.write(fp, f"crops/{sub_}/{crop}")
            index.append({"crop": f"crops/{sub_}/{crop}", "file": it["file"], "page": b["page"],
                          "measure": b["measure"], "type": b["type"], "miss": b["miss"], "extra": b["extra"],
                          "ident": b.get("ident") or "", "ident_name": IDENT_NAMES.get(b.get("ident") or "", "")})
        z.writestr("crops_index.json", json.dumps(index, ensure_ascii=False, indent=1))
        # [v9.61] 틀린 마디·확인할 마디가 있는 곡의 Audiveris 인식 파일(.omr). PC에 따라 다르게 읽혀 다른 곳에서 재현되지 않는
        # 오류(첫사랑 25마디·10월의 어느 멋진 날에 25마디)를 그 PC의 인식 그대로 살펴보기 위해서다. 틀린 곡부터 12MB까지.
        left, oidx = 12 * 1024 * 1024, []
        need = [it for it in items if it["status"] == "ok" and (it.get("bad_measures") or it.get("suspect_measures"))]
        for it in sorted(need, key=lambda q: (-len(q.get("bad_measures") or []), -len(q["blobs"]))):
            fp = Path(it.get("omr_file") or "")
            try:
                if not it.get("omr_file") or not fp.is_file() or fp.stat().st_size > left:
                    continue
                for src in (fp, fp.with_suffix(".mxl")):
                    if src.is_file():
                        z.write(src, f"omr/{it['id']}{src.suffix}", compress_type=zipfile.ZIP_STORED)
                        left -= src.stat().st_size
                oidx.append({"omr": f"omr/{it['id']}.omr", "file": it["file"], "bad": it.get("bad_measures"),
                             "suspect": it.get("suspect_measures"), "notes": it.get("notes"), "detail": it.get("bad_detail")})
            except OSError:
                continue
        z.writestr("omr_index.json", json.dumps(oidx, ensure_ascii=False, indent=1, default=str))
    return zp
