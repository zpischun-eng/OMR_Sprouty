# omr_bridge/document_adapter.py
# ---------------------------------------------------------------------------
# [2단계] 기존 editor_app_qt.py가 쓰던 omr.document.run_document()와
# 완전히 동일한 인터페이스(반환 객체의 .stacked_bgr/.ctx/.pages/.warnings)를
# 제공하는 어댑터. 내부 구현만 omr_bridge(Audiveris 경유)로 바뀐다.
#
# 설계 근거: HYBRID_OMR_PLAN_v6.md 계획 — "editor_app_qt.py는 그대로
# 재사용, 인식 엔진만 교체". editor_app_qt.py 쪽 변경을 최소화하기 위해
# 기존 DocumentResult와 동일한 모양의 객체를 반환한다.
#
# 1단계 MVP 한계(계획서에 이미 기록된 대로, 후속 단계에서 확장):
# - 이미지 입력만 지원(PDF는 다음 단계)
# - 화음이 있어도 첫 음만 사용(Tier2에서 다성부 확장)
# - 다중 페이지 병합은 아직 없음(단일 페이지 문서 기준)
# ---------------------------------------------------------------------------
import numpy as np
import cv2
import tempfile
from dataclasses import dataclass, field
import os
from pathlib import Path

from omr_bridge.audiveris_runner import run_single, AudiverisResult, AudiverisNotFound
from omr_bridge.merge import build_ctx


@dataclass
class PageInfo:
    index: int
    n_systems: int
    dy_norm: float
    dy_orig: int
    h_orig: int
    key: int = 0
    time_signature: tuple = (0, 0)


@dataclass
class DocumentResult:
    stacked_bgr: np.ndarray
    ctx: dict
    pages: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


class OmrBridgeError(Exception):
    """Audiveris 인식 실패 등 사용자에게 그대로 보여줄 오류."""


# PDF를 이미지로 만들 때의 크롭 오프셋·dpi를 이미지 경로별로 기억해 둔다 —
# 곡 정보(PDF 텍스트) 좌표를 같은 이미지 픽셀 좌표로 바꾸는 데 필요하다.
_PDF_RENDER_META = {}


def _render_pdf_page_to_image(pdf_path: str, page_index: int = 0,
                               dpi: int = 400) -> str:
    """PDF 한 페이지를 고해상도 PNG로 렌더링해 임시 파일 경로를 반환한다.

    [PDF 지원 추가] Audiveris에 PDF를 직접 넣을 수도 있지만, 그러면
    "Audiveris가 실제로 본 이미지"와 "화면 왼쪽 패널에 보여줄 원본
    이미지"가 서로 다른 렌더링(둘 다 같은 PDF에서 나왔어도 해상도·
    렌더링 엔진이 다르면 좌표계가 미세하게 어긋날 위험이 있음)이 될 수
    있다. 좌우 100% 일치를 설계 원칙(계획서 3.3절)으로 삼고 있으므로,
    PDF를 먼저 이미지로 직접 렌더링해서 그 파일 하나를 그대로 Audiveris
    입력과 화면 표시 양쪽에 동일하게 쓴다(이번 데모곡 제작 때 검증된
    것과 같은 방식).

    dpi=400은 실사용 검증에서 확인된 안전한 값이다(150dpi는 Audiveris
    가 아예 인식을 거부할 정도로 낮았던 사고가 있었음).
    """
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(pdf_path)
    if len(pdf) == 0:
        raise OmrBridgeError("PDF에 페이지가 없습니다.")
    page = pdf[page_index]
    from omr_bridge.book import page_dpi
    from omr_bridge.book import small_staff_dpi, smooth_scaled, PDF_DPI
    dpi = page_dpi([page.get_size()], dpi)                # [v10.10] 쪽 크기가 비정상으로 큰 PDF
    dpi = small_staff_dpi(pdf, dpi)                       # [v10.70] 해상도가 낮은 스캔
    scale = dpi / 72.0
    bitmap = page.render(scale=scale)
    pil_image = bitmap.to_pil()
    if dpi > PDF_DPI:
        import numpy as _np
        from PIL import Image as _Im
        pil_image = _Im.fromarray(smooth_scaled(_np.array(pil_image.convert("L")), dpi))

    # [처리 속도 개선] 렌더링 직후 그대로 쓰면 페이지 여백까지 포함된
    # 큰 이미지(A4 기준 400dpi ≈ 3300x4700)를 그대로 Audiveris에 넣게
    # 되어, 실제 내용(악보)이 페이지 일부에만 있어도 나머지 흰 여백
    # 때문에 인식 시간이 크게 늘어난다(실측: 여백 포함 34.5초 -> 실제
    # 내용만 크롭 21.8초, 약 40% 단축). 데모곡 제작 때 썼던 것과 같은
    # 방식으로 실제 잉크가 있는 영역만 남기고 자동으로 잘라낸다.
    import numpy as np
    arr = np.array(pil_image.convert("L"))
    rows = np.where(arr.min(axis=1) < 200)[0]
    cols = np.where(arr.min(axis=0) < 200)[0]
    crop_x0 = crop_y0 = 0
    if len(rows) and len(cols):
        pad = int(dpi * 0.1)  # 여유 여백(약 0.1인치)
        x0 = max(0, cols.min() - pad)
        y0 = max(0, rows.min() - pad)
        x1 = min(pil_image.width, cols.max() + pad)
        y1 = min(pil_image.height, rows.max() + pad)
        pil_image = pil_image.crop((x0, y0, x1, y1))
        crop_x0, crop_y0 = int(x0), int(y0)

    work_dir = tempfile.mkdtemp(prefix="omr_bridge_pdf_")
    out_path = str(Path(work_dir) / f"page{page_index + 1}.png")
    pil_image.save(out_path)
    _PDF_RENDER_META[out_path] = {"pdf": pdf_path, "page": page_index, "dpi": dpi,
                                  "x0": crop_x0, "y0": crop_y0}
    return out_path


def _imread_unicode(path: str):
    """[한글 경로 버그 수정 — 실사용 검증] cv2.imread는 Windows에서 경로에 한글 등 비영문
    문자가 있으면 파일을 못 읽고 None을 돌려준다("선린교가.jpeg" → '이미지를 읽을 수 없습니다').
    파일을 바이트로 읽은 뒤 cv2.imdecode로 해석하면 경로 문자와 무관하게 읽힌다."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- 인식 결과 캐시
# [로딩 속도 — 실사용 피드백] 불러오기 시간의 97%가 Audiveris(측정: 47.8초 중 46.4초)이고
# 우리 코드는 2초 남짓이다. 같은 이미지를 다시 열 때마다 Audiveris를 다시 돌릴 이유가
# 없으므로, 입력 이미지 내용(해시)을 열쇠로 결과(.omr/.mxl)를 저장해 두고 재사용한다.
# 프로그램과 함께 배포하는 데모곡 결과도 같은 형식으로 동봉해, 시작할 때 Audiveris를
# 아예 돌리지 않게 한다. CACHE_VERSION을 올리면(엔진·변환 방식 변경 시) 전부 무효가 된다.
CACHE_VERSION = "audiveris-5.11.0/r3"     # [v8.24] r3: 빔 두께 다시 인식 판단을 바꿔 예전 결과를 버린다 · [v6.82] r2: 동시 검증 중 다른 곡의 빔 옵션이 섞여 든 인식 결과를 버린다
# [v7.31] 60 → 3000곡·2 GB. 60곡만 남겨 두어 일괄 검증(584곡)에서는 거의 모든 곡의 Audiveris 결과가 지워져
# 매번 처음부터 다시 인식했다(v7.13의 전처리 표시 보관이 빛을 못 본 진짜 까닭). 한 곡 결과는 보통 0.2 MB 안팎.
_CACHE_MAX_ENTRIES = 3000
_CACHE_MAX_BYTES = 2 * 1024 ** 3


def _user_cache_root() -> Path:
    from omr_bridge.paths import user_cache_root          # [v3.30] 운영체제별(맥: ~/Library/Caches)
    return user_cache_root() / "omr_cache"


def _bundled_cache_root() -> Path:
    return Path(__file__).resolve().parent.parent / "resource_dist" / "omr_cache"


def _cache_key(image_path: str) -> str:
    import hashlib
    from omr_bridge import ocr_data
    h = hashlib.sha1((CACHE_VERSION + ocr_data.cache_tag()).encode("utf-8"))   # [v3.20] 글자 인식 켜면 새로
    hf = hashlib.sha1()                                    # [v7.13] 그림 파일 자체의 지문(전처리 표시 보관용)
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            hf.update(chunk)
    # [v3.80] 색 있는 그림은 인식 전처리(색 잉크 → 검정)가 바뀌었으므로 예전 결과를 다시 쓰지 않는다
    # (흑백 그림의 캐시·함께 넣은 데모 캐시는 그대로 유효)
    try:
        from omr_bridge.ink_prep import cached_prep_tag
        h.update(cached_prep_tag(image_path, hf.hexdigest(), _user_cache_root()).encode("ascii"))
    except Exception:
        pass
    return h.hexdigest()[:24]


def _cache_get(key: str):
    import json
    for root in (_user_cache_root(), _bundled_cache_root()):
        d = root / key
        omr, mxl, meta = d / "result.omr", d / "result.mxl", d / "meta.json"
        if omr.exists() and mxl.exists():
            try:
                uf = json.loads(meta.read_text(encoding="utf-8")).get("upscale_factor", 1.0)
            except Exception:
                uf = 1.0
            try:
                os.utime(d, None)               # 최근 사용 표시(오래된 것부터 정리)
            except OSError:
                pass
            return AudiverisResult(status="ok", mxl_path=str(mxl), omr_path=str(omr),
                                   upscale_factor=uf)
    return None


def _cache_put(key: str, res):
    import json, shutil
    try:
        root = _user_cache_root()
        d = root / key
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(res.omr_path, d / "result.omr")
        shutil.copyfile(res.mxl_path, d / "result.mxl")
        (d / "meta.json").write_text(json.dumps({"upscale_factor": res.upscale_factor,
                                                 "version": CACHE_VERSION}), encoding="utf-8")
        entries = sorted((x for x in root.iterdir() if x.is_dir()), key=lambda x: x.stat().st_mtime)
        for old in entries[:-_CACHE_MAX_ENTRIES]:
            shutil.rmtree(old, ignore_errors=True)
        entries = entries[-_CACHE_MAX_ENTRIES:]
        if len(entries) > 200:                  # 크기 상한(가끔만 셈 — 200곡 넘을 때)
            sizes = []
            for x in entries:
                try:
                    sizes.append(sum(f.stat().st_size for f in x.iterdir() if f.is_file()))
                except OSError:
                    sizes.append(0)
            total = sum(sizes)
            i = 0
            while total > _CACHE_MAX_BYTES and i < len(entries) - 1:
                shutil.rmtree(entries[i], ignore_errors=True)
                total -= sizes[i]
                i += 1
    except Exception:
        pass                                    # 캐시는 부가 기능 — 실패해도 인식 결과는 정상


def clear_cache():
    import shutil
    shutil.rmtree(_user_cache_root(), ignore_errors=True)


def attach_pdf_text(ctx, pdf_meta, pdf_page_warnings):
    """[v2.00 분리] PDF 텍스트 레이어에서 곡 정보·가사·나머지 글자를 뽑아 ctx에 붙이고, 글자와 겹치는
    셈여림을 거른다(한 페이지·여러 페이지 공통). pdf_meta = {pdf, page, dpi, x0, y0}."""
    # [곡 정보] PDF에서 온 입력이면 텍스트 레이어에서 제목/작사작곡/빠르기말을 뽑는다.
    ctx["header_items"] = []
    if pdf_meta and ctx["staves"]:
        try:
            from omr_bridge.pdf_header import extract_header_items
            ctx["header_items"] = extract_header_items(
                pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"],
                pdf_meta["x0"], pdf_meta["y0"], ctx["staves"][0],
                ctx["staves"][1] - ctx["staves"][0])
        except Exception:
            ctx["header_items"] = []   # 곡 정보는 부가 기능 — 실패해도 인식 결과는 정상 제공
    # [v6.14] 한글 글꼴(명조·고딕) — 가사를 원본과 같은 갈래의 글꼴로 그리려고
    ctx["hangul_font"] = None
    if pdf_meta:
        try:
            from omr_bridge.pdf_header import hangul_font_style
            ctx["hangul_font"] = hangul_font_style(pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"],
                                                   pdf_meta["y0"], ctx["staves"][0] if ctx["staves"] else None)
        except Exception:
            ctx["hangul_font"] = None
    # [가사 — PDF 인식분만] 각 시스템(줄) 오선 아래 글자를 절별 토큰으로 뽑는다.
    # 음표에 붙이는 일은 Score가 만들어진 뒤 편집기에서 한다(model.attach_lyrics).
    # [v3.80] 박자표: 악보 글꼴로 찍힌 숫자가 글자 층에 있으면 그대로 읽는다(그림 인식보다 정확)
    ctx["pdf_time_sigs"] = []
    if pdf_meta and ctx["staves"]:
        try:
            from omr_bridge.pdf_header import extract_time_signatures, extract_breath_marks, extract_music_glyphs
            ctx["pdf_glyphs"] = extract_music_glyphs(
                pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"], pdf_meta["x0"], pdf_meta["y0"])      # [v9.71]
            ctx["pdf_breaths"] = extract_breath_marks(
                pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"], pdf_meta["x0"], pdf_meta["y0"])      # [v9.62]
            ctx["pdf_time_sigs"] = extract_time_signatures(
                pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"], pdf_meta["x0"], pdf_meta["y0"])
        except Exception:
            ctx["pdf_time_sigs"] = []
        try:                                                  # [v10.10] 음악 글꼴을 모양으로 읽는다(어느 악보 프로그램이든)
            from omr_bridge import pdf_glyphs as _pg
            ctx["glyphs"] = _pg.from_pdf(pdf_meta, ctx["staves"])
            if any(g.get("code") for g in ctx["glyphs"]):      # [v11.0] 번호를 믿을 수 있는 악보 프로그램의 PDF: 이음줄·쐐기도 도형에서 읽는다
                from omr_bridge import pdf_vectors as _pv
                ctx["vectors"] = _pv.read_page(pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"], pdf_meta["x0"], pdf_meta["y0"])
            if ctx["glyphs"]:
                _st = [ctx["staves"][i:i + 5] for i in range(0, len(ctx["staves"]) - 4, 5)]
                _old, _tsg = ctx["pdf_time_sigs"], [g for g in ctx["glyphs"] if g["key"].startswith("ts")]
                ctx["pdf_time_sigs"] = _pg.time_signatures(ctx["glyphs"], _st)
                # 글자 번호로 읽은 것도, 그 숫자 가운데 하나가 모양으로 확인되면 쓴다
                ctx["pdf_time_sigs"] += [q for q in _old if not any(abs(q["x0"] - n["x0"]) < 20 and abs(q["y0"] - n["y0"]) < 40 for n in ctx["pdf_time_sigs"])
                                         and any(q["x0"] - 9 < (g["x0"] + g["x1"]) / 2.0 < q["x1"] + 9 and q["y0"] - 9 < (g["y0"] + g["y1"]) / 2.0 < q["y1"] + 9
                                                 and int(g["key"][2]) in (q["beats"] % 10, q["beat_type"] % 10) for g in _tsg)]
                _have = list(ctx.get("pdf_glyphs") or [])
                ctx["pdf_glyphs"] = _have + [q for q in _pg.as_letters(ctx["glyphs"]) if not any(
                    q[0] == h[0] and abs(q[1] - h[1]) < 8 and abs(q[2] - h[2]) < 8 for h in _have)]
        except Exception:
            import traceback
            traceback.print_exc()
            ctx["glyphs"] = []
    ctx["lyric_tokens"] = []
    if pdf_meta and ctx["staves"]:
        try:
            from omr_bridge.pdf_header import extract_lyric_tokens
            groups = ctx.get("staff_groups") or {}
            if not groups:
                st = ctx["staves"]
                groups = {i: [st[i * 5:(i + 1) * 5]] for i in range(len(st) // 5)}
            il_ = ctx["staves"][1] - ctx["staves"][0]
            # 보표마다 (줄, 보표번호, 위, 아래, 바로 아래 보표의 위, 비울 높이)
            flat = [(li, si + 1, g[0], g[4]) for li, grp in sorted(groups.items())
                    for si, g in enumerate(grp)]
            staves_ = []
            for k, (li, sn, top_, bot_) in enumerate(flat):
                nxt = flat[k + 1] if k + 1 < len(flat) else None
                same_sys = nxt is not None and nxt[0] == li
                staves_.append((li, sn, top_, bot_, nxt[2] if nxt else None,
                                (1.2 if same_sys else 2.5) * il_))
            ctx["lyric_tokens"] = extract_lyric_tokens(
                pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"],
                pdf_meta["x0"], pdf_meta["y0"], staves_, il_)
            ctx["_lyric_staves"] = staves_
        except Exception:
            ctx["lyric_tokens"] = []
    # [셈여림 — PDF 텍스트 겹침 필터] PDF에서 실제 '글자'(가사·제목·빠르기말)가 있는
    # 자리에서 나온 셈여림은 글자를 기호로 오인한 것이다. 신뢰도 필터를 통과했더라도
    # 글자 상자와 절반 이상 겹치면 버린다(이미지 입력에는 적용되지 않음).
    if pdf_meta and ctx.get("dynamics"):
        try:
            from omr_bridge.pdf_header import _pdf_chars
            chars = _pdf_chars(pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"],
                               pdf_meta["x0"], pdf_meta["y0"])
            uf = ctx.get("_upscale_factor") or 1.0
            kept, dropped = [], 0
            for dyn in ctx["dynamics"]:
                if dyn.get("w") is None:
                    kept.append(dyn)
                    continue
                dx0, dy0 = (dyn["x"] - dyn["w"] / 2) / uf, (dyn["y"] - dyn["h"] / 2) / uf
                dx1, dy1 = dx0 + dyn["w"] / uf, dy0 + dyn["h"] / uf
                area = max(1.0, (dx1 - dx0) * (dy1 - dy0))
                over = [c for c in chars if max(0, min(dx1, c[3]) - max(dx0, c[2])) *
                        max(0, min(dy1, c[1]) - max(dy0, c[0])) > 0.3 * area]
                # [예외 — 실사용 검증] 셈여림을 '글자'로 넣은 PDF도 있다("봄이 오면": p가
                # 텍스트). 겹친 글자가 그 셈여림 자체(p, mf …)면 진짜 셈여림이므로 남긴다.
                spelled = "".join(c[4] for c in sorted(over, key=lambda c: c[2])).strip().lower()
                hit = bool(over) and spelled != dyn["key"]
                if over and not hit:
                    # [v8.10] 그 글자가 더 긴 낱말의 일부면(바로 옆에 붙은 글자가 있음) 셈여림이 아니다 —
                    # 'a tempo'의 'mp'(오 내 사랑 18마디). 띄어 쓴 'pp a tempo'의 pp는 남는다.
                    ox0, ox1 = min(c[2] for c in over), max(c[3] for c in over)
                    oy0, oy1 = min(c[0] for c in over), max(c[1] for c in over)
                    hh = max(1.0, oy1 - oy0)
                    for c in chars:
                        if c in over or not (c[4] or "").strip().isalpha():
                            continue
                        if min(oy1, c[1]) - max(oy0, c[0]) < 0.4 * hh:
                            continue
                        if 0 <= ox0 - c[3] < 0.25 * hh or 0 <= c[2] - ox1 < 0.25 * hh:
                            hit = True
                            break
                if hit:
                    dropped += 1
                else:
                    kept.append(dyn)
            ctx["dynamics"] = kept
            if dropped:
                pdf_page_warnings.append(f"가사·글자와 겹치는 셈여림 {dropped}개는 글자 오인으로 보고 제외했습니다")
        except Exception:
            pass
    # [나머지 글자] Andante·Piano·절 번호 등 — 원본 자리에 그대로 표시(편집기에서 header_items와 함께 그림)
    ctx["text_items"] = []
    if pdf_meta and ctx["staves"]:
        try:
            from omr_bridge.pdf_header import extract_other_text
            il_ = ctx["staves"][1] - ctx["staves"][0]
            sl_ = ctx.get("staff_left") or {}
            def _ly_bot(li_, sn_):                # [v6.60] 가사로 읽은 맨 아래 줄까지(7절 성가는 9칸을 넘는다)
                ys_ = [t_["y"] + 0.8 * il_ for t_ in (ctx.get("lyric_tokens") or [])
                       if t_.get("line") == li_ and t_.get("staff") == sn_]
                return max(ys_) if ys_ else 0.0
            zones = [(bot + 0.3 * il_, min(max(bot + 9 * il_, _ly_bot(li_, _sn)),
                                           (nxt - mg_) if nxt is not None else 1e9),
                      (sl_.get(li_) or 0) - 0.5 * il_)
                     for (li_, _sn, _top, bot, nxt, mg_) in ctx.get("_lyric_staves", [])]
            uf = ctx.get("_upscale_factor") or 1.0
            boxes = [((d_["x"] - d_["w"] / 2) / uf, (d_["y"] - d_["h"] / 2) / uf,
                      (d_["x"] + d_["w"] / 2) / uf, (d_["y"] + d_["h"] / 2) / uf)
                     for d_ in ctx.get("dynamics", []) if d_.get("w") is not None]
            ctx["text_items"] = extract_other_text(
                pdf_meta["pdf"], pdf_meta["page"], pdf_meta["dpi"], pdf_meta["x0"], pdf_meta["y0"],
                ctx["staves"][0] - 2.5 * il_, zones, boxes, il_)
        except Exception:
            ctx["text_items"] = []

    return ctx


def run_document(source, target_width: int = None, page_range=None,
                 progress=None, with_metadata: bool = True) -> DocumentResult:
    """omr.document.run_document()와 동일한 시그니처/반환 형태.

    target_width, page_range, with_metadata는 현재 MVP에서 사용하지
    않는다(기존 시그니처와의 호환을 위해 인자만 받아둔다 — 2단계 이후
    필요해지면 채운다).
    """
    if isinstance(source, (list, tuple)):
        raise OmrBridgeError("이미지 배열 직접 입력은 아직 지원하지 않습니다(1단계 MVP)")

    path = str(source)
    pdf_page_warnings = []
    if path.lower().endswith(".pdf"):
        import pypdfium2 as pdfium
        n_pages = len(pdfium.PdfDocument(path))
        if n_pages > 1:
            # [PDF 지원 추가] 여러 페이지 자동 병합은 아직 범위 밖 —
            # 우선 첫 페이지만 처리하고, 몇 페이지가 더 있는지 사용자에게
            # 명확히 알린다(조용히 나머지를 버리지 않는다).
            pdf_page_warnings.append(
                f"이 PDF는 {n_pages}페이지입니다 — 현재는 첫 페이지만 "
                f"인식합니다(여러 페이지 자동 병합은 다음 단계 예정)."
            )
        path = _render_pdf_page_to_image(path, page_index=0)

    if progress:
        progress(1, 1)

    import tempfile
    work_dir = tempfile.mkdtemp(prefix="omr_bridge_")
    key = _cache_key(path)
    res = _cache_get(key)
    from_cache = res is not None
    if res is None:
        # [한글 경로 안전장치] 경로에 비영문 문자가 있으면 Audiveris(Java)에는 영문 이름의
        # 임시 사본을 넘긴다(Windows 언어 설정에 따라 Java가 한글 경로를 못 여는 경우 대비).
        aud_src = path
        try:
            path.encode("ascii")
        except UnicodeEncodeError:
            import shutil
            aud_src = os.path.join(work_dir, "input" + (Path(path).suffix.lower() or ".png"))
            shutil.copyfile(path, aud_src)
        try:
            res = run_single(aud_src, work_dir)
        except AudiverisNotFound as ex:
            raise OmrBridgeError(str(ex)) from None
        if res.status == "ok":
            _cache_put(key, res)
    if res.status != "ok":
        raise OmrBridgeError(
            f"Audiveris 인식에 실패했습니다: {res.error}\n"
            f"로그: {res.log_path}"
        )

    img_bgr = _imread_unicode(path)
    if img_bgr is None:
        raise OmrBridgeError(f"이미지를 읽을 수 없습니다: {path}")
    oh, ow = img_bgr.shape[:2]

    merge_result = build_ctx(res.omr_path, res.mxl_path, ow, oh, res.upscale_factor)
    ctx = merge_result.ctx
    # [v6.30] 마디줄 없는 긴 줄(가곡 등)에서 Audiveris가 박자 위치를 못 정해 음표를 버렸으면 가상 마디줄로 다시 읽는다
    fm_note = None
    try:
        from omr_bridge import free_meter
        fm = free_meter.retry(path, img_bgr, res, ctx, work_dir, run_single, _cache_get, _cache_put, _cache_key)
        if fm:
            res, cuts, fm_note = fm
            merge_result = build_ctx(res.omr_path, res.mxl_path, ow, oh, res.upscale_factor)
            ctx = merge_result.ctx
            free_meter.drop_virtual_bars(ctx, cuts)
            ctx["_free_meter_cuts"] = cuts
    except Exception:
        import traceback
        traceback.print_exc()
    if fm_note:
        ctx["_bridge_notes"] = [fm_note]
    ctx["_omr_path"] = res.omr_path       # [v1.40] 미인식 잉크 찾기에서 인식된 기호 상자를 읽는다

    # editor_app_qt.py가 ctx["image_clean"].shape[:2] 로 (cw,ch)를 읽어
    # sx,sy = ow/cw, oh/ch 를 계산한다. 우리는 sx=sy=1/upscale_factor 를
    # 의도했으므로, "clean" 이미지 크기 = Audiveris에 실제로 넣은(업스케일된)
    # 이미지 크기로 맞춰서 이 계산식이 그대로 성립하게 한다.
    aw = int(round(ow * res.upscale_factor))
    ah = int(round(oh * res.upscale_factor))
    ctx["image_clean"] = np.zeros((ah, aw), dtype=np.uint8)  # 내용은 안 씀, shape만 필요

    n_systems = len(ctx["staves"]) // 5
    page_info = PageInfo(
        index=0, n_systems=n_systems, dy_norm=0.0, dy_orig=0, h_orig=oh,
        key=ctx["recognition"]["key"], time_signature=ctx["recognition"]["time_signature"],
    )

    pdf_meta = _PDF_RENDER_META.get(path)
    attach_pdf_text(ctx, pdf_meta, pdf_page_warnings)

    warnings = list(merge_result.warnings)
    if warnings:
        warnings = [f"인식-좌표 결합 시 {len(warnings)}건의 불일치가 있었습니다 "
                    f"(일부 음표 위치가 부정확할 수 있음)"] + warnings[:5]
    warnings = pdf_page_warnings + warnings

    return DocumentResult(
        stacked_bgr=img_bgr, ctx=ctx, pages=[page_info], warnings=warnings,
    )
