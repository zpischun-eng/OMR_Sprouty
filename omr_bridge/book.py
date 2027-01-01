# omr_bridge/book.py
# ---------------------------------------------------------------------------
# [v2.00 여러 페이지] 여러 페이지 PDF를 Audiveris '책(book)'으로 한 장씩 이어서 인식하고, 페이지마다
# 한 페이지 처리(page_builder)를 그대로 거친 뒤 좌표·마디 번호·줄 번호를 옮겨 한 곡(Score)으로 잇는다.
#
#  · 인식: 페이지를 우리가 한 페이지 경로와 똑같이 그려(400dpi, 여백 자름) '여러 장 TIFF' 하나로 묶어
#    Audiveris에 책으로 넘긴다. 1장은 TIFF로, 2장부터는 저장된 book.omr에 '-sheets N'으로 이어서.
#    (PDF를 그대로 넘기면 Audiveris가 PDFBox로 다르게 그려 인식 결과가 달라졌다 — "교회" 1쪽 피아노
#    3마디가 MusicXML에서 빠짐. 같은 그림을 쓰면 한 페이지 경로와 결과가 같다.)
#    실행마다 그 장의 MusicXML만 내보내지므로 sheetN.mxl로 따로 보관한다.
#  · 캐시: %LOCALAPPDATA%/Sprouty/omr_cache/book_<PDF 해시>/ — 인식한 장은 다시 열 때 바로 나온다.
#  · 좌표: 페이지 그림은 Audiveris가 본 그림과 같은 크기(400dpi, 여백 자르지 않음)로 우리가 그린다.
#    한 곡 안에서는 페이지를 세로로 이어 붙인 좌표(페이지 k의 y + 앞 페이지 높이 합)를 쓴다.
#  · 파트: 시트 안의 파트 번호는 그 시트 기준이라, book.xml의 논리 파트(logical-id)로 바꿔 곡 전체에서
#    같은 파트가 같은 번호가 되게 한다(예: "교회" 1장 = 합창 1보표 + 피아노, 2장 = 합창 2보표 + 피아노).
# ---------------------------------------------------------------------------
import hashlib
from omr_bridge.watchdog import run_tree as _run_tree
import json
import os
import re
import shutil
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PDF_DPI = 400


def _cache_root() -> Path:
    from omr_bridge.paths import user_cache_root          # [v3.30] 운영체제별(맥: ~/Library/Caches)
    return user_cache_root() / "omr_cache"


MAX_PAGE_PIXELS = 40_000_000          # 이보다 크면 비정상(A3 400dpi가 3천1백만 화소)
SAFE_PAGE_PIXELS = 18_000_000         # Audiveris는 2천만 화소가 넘는 그림을 받지 않는다


def page_dpi(sizes_pt, base=PDF_DPI):
    """[v10.10] 쪽 크기가 비정상으로 크게 적힌 PDF(그림을 72dpi로 넣은 것 등: 2억 화소가 넘음)는 해상도를 낮춰 그린다. 보통 악보는 그대로 400."""
    a = max((w * h / 72.0 ** 2 for w, h in sizes_pt), default=0.0)
    return base if a * base * base <= MAX_PAGE_PIXELS else int((SAFE_PAGE_PIXELS / a) ** 0.5)


SMALL_STAFF_GAP = 17                  # [v10.70] 오선 간격(화소)이 이보다 좁으면 키워서 읽는다. 시험 악보 223곡에서 다음으로 좁은 곡이 20
GOOD_STAFF_GAP = 29


def staff_gap(gray) -> int:
    """오선 줄 사이 간격(화소): 세로로 훑어 검은 획이 시작되는 자리 사이의 거리 가운데 가장 흔한 것. 모르면 0."""
    a = gray[:, ::7] < 160
    c = np.zeros(120, int)
    for j in range(a.shape[1]):
        d = np.diff(np.flatnonzero(np.diff(a[:, j].astype(np.int8)) == 1))
        np.add.at(c, d[d < 120], 1)
    return int(np.argmax(c[5:]) + 5) if c[5:].sum() >= 200 else 0


def small_staff_dpi(doc, dpi) -> int:
    """[v10.70] 해상도가 낮은 스캔(오선 간격이 좁음)은 최대 2배까지 키운다(사랑의 서약: 15 → 29). 보통 악보는 그대로."""
    gaps = [g for g in (staff_gap(np.array(doc[i].render(scale=dpi / 72.0).to_pil().convert("L"))) for i in range(min(3, len(doc)))) if g]
    if not gaps or min(gaps) > SMALL_STAFF_GAP:
        return dpi
    new = int(dpi * min(2.0, GOOD_STAFF_GAP / float(min(gaps))))
    big = max(doc[i].get_size()[0] * doc[i].get_size()[1] for i in range(len(doc))) / 72.0 ** 2
    return new if big * new * new <= SAFE_PAGE_PIXELS else dpi


def smooth_scaled(gray, dpi):
    """키운 그림의 계단을 다듬는다(1비트 스캔을 2배로 늘리면 획의 가장자리가 톱니가 된다)."""
    import cv2
    b = cv2.GaussianBlur(gray, (0, 0), dpi / PDF_DPI * 0.4).astype(np.float32)
    return np.clip((b - 128.0) * 2.2 + 128.0, 0, 255).astype(np.uint8)


def staffless_pages(pdf_path: str) -> list:
    """[v10.10] 오선이 전혀 없는 쪽 번호들(0부터). 긴 가로줄 잉크가 오선 한 줄(다섯 줄)의 3할에도 못 미칠 때만. 모든 쪽이 그러면 빈 목록."""
    import cv2
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf_path)
    out = []
    for i in range(len(doc)):
        w_pt = max(1.0, doc[i].get_size()[0])
        g = np.array(doc[i].render(scale=1400.0 / w_pt).to_pil().convert("L"))
        ink = (g < 190).astype(np.uint8)
        k = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 56), np.uint8))
        rows = k.sum(axis=1)
        if rows.sum() < 5 * 0.3 * g.shape[1]:
            out.append(i)
    return out if len(out) < len(doc) else []


def n_pdf_pages(pdf_path: str) -> int:
    import pypdfium2 as pdfium
    try:
        return len(pdfium.PdfDocument(pdf_path))
    except pdfium.PdfiumError as ex:                      # [v10.10] 받다가 끊긴 파일, 이름만 .pdf인 파일 등
        import os as _os
        raise RuntimeError(f"PDF 파일을 열 수 없습니다(손상되었거나 PDF가 아닙니다 · {_os.path.getsize(pdf_path):,}바이트)") from ex


# [v2.53] 책 캐시 판(版). 예전엔 열쇠가 PDF 내용뿐이라, 처음 인식한 결과(그때 프로그램·그때 실행 상태
# 그대로)를 영원히 다시 썼다 — 한 페이지 캐시는 CACHE_VERSION이 바뀌면 무효가 되는데 책은 그렇지 않았다.
# 인식 방식(장 처리·자르기·내보내기)이 바뀌면 올린다.
BOOK_CACHE_VERSION = "book-r10f"   # r10: [v10.20] 그림 조각 기호 읽기 · r9: [v10.10] PDF 음악 글꼴 읽기 · r8: [v8.24] 빔 두께 다시 인식 판단 · r3: [v3.80] 색 잉크 전처리, r4: [v4.50] X 머리, r5: [v4.54] 빔 두께 재인식, r6: [v6.83] 마름모 머리


_DPI_SEEN = {}


def _book_dpi(pdf_path) -> int:
    """이 PDF를 그릴 해상도(쪽 크기와 오선 간격으로). 같은 파일은 한 번만 잰다."""
    import os as _os
    import pypdfium2 as pdfium
    try:
        st = _os.stat(pdf_path)
        k = (str(pdf_path), st.st_size, st.st_mtime_ns)
        if k not in _DPI_SEEN:
            doc = pdfium.PdfDocument(str(pdf_path))
            _DPI_SEEN[k] = small_staff_dpi(doc, page_dpi([doc[i].get_size() for i in range(len(doc))]))
        return _DPI_SEEN[k]
    except pdfium.PdfiumError:                        # 열 수 없는 파일은 n_pdf_pages가 알맞은 말로 알린다
        return PDF_DPI


def fill_empty_runs(omr, n: int) -> int:
    """[v10.90] .omr의 n번째 장에서 줄(runs)이 하나도 없는 run-table을 빈 줄로 채운다. 고친 개수."""
    omr = Path(omr)
    tmp = omr.with_suffix(".fix")
    done = [0]

    def fill(m):
        size = {k: int(v) for k, v in re.findall(r'(width|height)="(\d+)"', m[1])}
        done[0] += 1
        k = "width" if "VERTICAL" in m[1] else "height"
        head = m[1] if size[k] else m[1].replace(f'{k}="0"', f'{k}="1"')      # [v11.10] 폭이 0이면 채울 줄도 0개라 그대로 비어 있었다
        return head + ">" + "<runs></runs>" * max(1, size[k]) + "</run-table>"
    with zipfile.ZipFile(omr) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for i in zi.infolist():
            d = zi.read(i)
            if i.filename.endswith(f"sheet#{n}/sheet#{n}.xml"):
                d = re.sub(r"(<run-table[^>]*?)\s*(?:/>|>\s*</run-table>)", fill, d.decode("utf-8")).encode("utf-8")
            zo.writestr(i, d)
    if done[0]:
        os.replace(tmp, omr)
    else:
        tmp.unlink()
    return done[0]


def tuplet_boxes(omr, n: int):
    """.omr의 n번째 장에 있는 잇단 숫자 후보의 상자 [(x, y, w, h)]"""
    if not Path(omr).exists():
        return []
    try:
        with zipfile.ZipFile(omr) as z:
            root = ET.fromstring(z.read(f"sheet#{n}/sheet#{n}.xml"))
    except (KeyError, zipfile.BadZipFile, ET.ParseError):
        return []
    out = []
    for e in root.iter("tuplet"):
        b = e.find("bounds")
        if b is not None:
            out.append(tuple(int(b.get(k)) for k in ("x", "y", "w", "h")))
    return out


class BookJob:
    """여러 페이지 PDF 하나의 인식 작업(장 단위, 캐시)."""

    def __init__(self, pdf_path: str):
        self.src = pdf_path
        from omr_bridge import ocr_data
        h = hashlib.sha1((BOOK_CACHE_VERSION + ocr_data.cache_tag()).encode("utf-8"))   # [v3.20] 글자 인식 켜면 새로
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self._dpi = _book_dpi(pdf_path)
        if self._dpi > PDF_DPI:                       # [v10.70] 키워 읽는 책은 예전 크기로 읽어 둔 것과 섞이지 않게 따로 둔다
            h.update(f"dpi{self._dpi}".encode("utf-8"))
        self.key = h.hexdigest()[:24]
        self.dir = _cache_root() / f"book_{self.key}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pdf = self.dir / "book.pdf"             # 영문 경로의 사본(Audiveris가 다음 장을 이 파일에서 읽는다)
        if not self.pdf.exists():
            blank = staffless_pages(pdf_path)
            if blank:                                 # [v10.10] 오선이 하나도 없는 쪽(가사만·빈 쪽)은 빼고 읽는다 — 그 한 쪽 때문에 곡 전체가 실패했다
                import pypdfium2 as pdfium
                src, dst = pdfium.PdfDocument(pdf_path), pdfium.PdfDocument.new()
                dst.import_pages(src, [i for i in range(len(src)) if i not in blank])
                dst.save(str(self.pdf))
            else:
                shutil.copyfile(pdf_path, self.pdf)
        self.n_pages = n_pdf_pages(str(self.pdf))
        self.omr = self.dir / "book.omr"
        self.tif = self.dir / "book.tif"

    def dpi(self) -> int:
        """이 책을 그리는 해상도(모든 쪽 공통)."""
        if getattr(self, "_dpi", None) is None:
            self._dpi = _book_dpi(str(self.pdf))
        return self._dpi

    def prepare(self, progress=None):
        """페이지 그림을 모두 그려 두고(pageN.png + 자른 위치) 여러 장 TIFF를 만든다(한 번만)."""
        meta = self._meta()
        if self.tif.exists() and len(meta.get("crops", [])) == self.n_pages:
            return
        from PIL import Image
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(self.pdf))
        crops, frames = [], []
        dpi = self.dpi()
        for i in range(self.n_pages):
            pil = doc[i].render(scale=dpi / 72.0).to_pil()
            from omr_bridge.ink_prep import ink_gray, has_color
            arr_ = np.array(pil.convert("RGB"))
            # [v3.80] 색 잉크(빨간 악보·색음표)는 검게 — 그냥 회색으로 바꾸면 밝은 색 머리가 사라진다
            pil = Image.fromarray(ink_gray(arr_)) if has_color(arr_) else pil.convert("L")
            if dpi > PDF_DPI:
                pil = Image.fromarray(smooth_scaled(np.array(pil), dpi))
            arr = np.array(pil)
            rows = np.where(arr.min(axis=1) < 200)[0]
            cols = np.where(arr.min(axis=0) < 200)[0]
            x0 = y0 = 0
            if len(rows) and len(cols):                  # 한 페이지 경로와 같은 여백 자르기(0.1인치 남김)
                pad = int(dpi * 0.1)
                x0, y0 = max(0, int(cols.min()) - pad), max(0, int(rows.min()) - pad)
                x1, y1 = min(pil.width, int(cols.max()) + pad), min(pil.height, int(rows.max()) + pad)
                pil = Image.fromarray(np.ascontiguousarray(arr[y0:y1, x0:x1]))     # [v10.10] pil.crop은 아주 큰 쪽(1억 7천만 화소 초과)에서 멈춘다
            pil = Image.fromarray(np.array(pil))        # pdfium 그림에 붙은 부가 정보를 떼어 낸다(TIFF 저장 오류 방지)
            pil.save(str(self.dir / f"page{i + 1}.png"))
            crops.append([x0, y0])
            # [v4.50] X 머리는 인식용 장(TIFF)에서만 검은 머리로(화면용 pageN.png는 원본 그대로)
            from omr_bridge.ink_prep import paint_x_heads
            _g, _nx = paint_x_heads(np.array(pil))
            try:
                from omr_bridge.ink_prep import cut_dangling_bars
                _g, _ncb = cut_dangling_bars(_g)          # [v6.83] 보표 밖으로 늘어진 마디줄 끊기
            except Exception:
                _ncb = 0
            from omr_bridge.pdf_vectors import solid_dashed_bars
            _g, _ndb = solid_dashed_bars(_g, str(self.pdf), i, dpi, x0, y0)
            frames.append(Image.fromarray(_g) if (_nx or _ncb or _ndb) else pil)
            if progress:
                progress(i + 1, self.n_pages)
        import cv2
        # 여러 장 TIFF(LZW). Pillow의 libtiff 저장은 큰 그림에서 오류가 나서 OpenCV로 쓴다.
        ok = cv2.imwritemulti(str(self.tif), [np.array(f) for f in frames],
                              [cv2.IMWRITE_TIFF_COMPRESSION, 5])
        if not ok:
            raise RuntimeError("여러 장 TIFF를 만들지 못했습니다")
        meta["crops"] = crops
        self._save_meta(meta)

    # ------------------------------------------------------------ 상태
    def _meta(self) -> dict:
        p = self.dir / "meta.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {"done": []}

    def _save_meta(self, meta):
        (self.dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def verify(self) -> list:
        """[v2.53 캐시 맞춤 검사] '끝난' 장마다 book.omr의 그 장과 sheetN.mxl이 같은 인식에서 나왔는지 본다.
        음표 위치·기둥·빔은 .omr에서, 음은 .mxl에서 가져와 합치므로 둘이 어긋나면(실행이 끊김, 1쪽이 다시
        처리돼 book.omr이 새로 만들어짐 등) 음이 빠지고 기둥·빔이 엉뚱해진다. 맞지 않는 장 번호 목록을 돌려준다.
        검사: ① .omr에 그 장이 있다 ② 마디 수(.omr stack = .mxl 첫 파트 measure) ③ 머리 수 ≥ 음 수."""
        import re
        import zipfile
        solo = set(self._meta().get("solo") or [])           # 따로 읽은 쪽은 제 책 하나에 둘 다 있어 어긋날 일이 없다
        lost = [n for n in solo if not self._solo(n).omr.exists()]
        if lost:
            return lost
        done = [n for n in self._meta().get("done", []) if (self.dir / f"sheet{n}.mxl").exists() and n not in solo]
        if not done:
            return []
        bad = []
        try:
            zo = zipfile.ZipFile(str(self.omr))
        except Exception:
            return done
        names = set(zo.namelist())
        for n in done:
            key = f"sheet#{n}/sheet#{n}.xml"
            if key not in names:
                bad.append(n)
                continue
            try:
                ox = zo.read(key).decode("utf-8", "replace")
                zm = zipfile.ZipFile(self.mxl(n))
                mx = zm.read([k for k in zm.namelist() if k.endswith(".xml") and "META" not in k][0]).decode(
                    "utf-8", "replace")
            except Exception:
                bad.append(n)
                continue
            n_stack = len(re.findall(r"<stack ", ox))
            first_part = mx.split("</part>")[0]
            n_meas = len(re.findall(r"<measure ", first_part))
            n_heads = len(re.findall(r"<head ", ox))
            n_notes = len(re.findall(r"<note[ >]", mx)) - len(re.findall(r"<rest", mx))
            if n_stack != n_meas or n_heads < 0.9 * n_notes:
                bad.append(n)
        return bad

    def reset_recognition(self):
        """[v2.53] 이 책의 인식 결과(book.omr·장별 .mxl·완료 기록)를 지운다 — 쪽 그림·자르기는 남긴다."""
        for p in [self.omr, self.dir / "book.mxl"] + list(self.dir.glob("sheet*.mxl")):
            try:
                p.unlink()
            except OSError:
                pass
        meta = self._meta()
        meta["done"] = []
        meta.pop("staves_checked", None), meta.pop("restaff", None)
        for q in meta.pop("solo", None) or []:
            shutil.rmtree(self.dir / f"solo{q}", ignore_errors=True)
        self._save_meta(meta) if hasattr(self, "_save_meta") else None

    def is_done(self, n: int) -> bool:
        return n in self._meta().get("done", []) and (self.dir / f"sheet{n}.mxl").exists()

    def mxl(self, n: int) -> str:
        return str(self.dir / f"sheet{n}.mxl")

    # ------------------------------------------------------------ 인식
    # ---- [v11.10] 책으로 잇는 인식이 실패한 쪽은 그 쪽만 따로
    _alone = False

    def _solo(self, n: int):
        """n쪽만 담은 한 쪽짜리 책. 책으로 이어 읽으면 저장 파일에 든 앞 장의 흠 때문에 그 쪽부터 끝까지 실패한다
        ("sheet is null" · 악장 둘로 나뉨 — 가곡 164곡 중 4곡). 그 쪽만 새 책으로 읽으면 앞 장과 얽히지 않는다."""
        import copy
        job = copy.copy(self)
        job._alone, job.n_pages = True, 1
        job.dir = self.dir / f"solo{n}"
        job.omr, job.tif = job.dir / "book.omr", job.dir / "book.tif"
        return job

    def _where(self, n: int):
        """n쪽의 인식 결과가 있는 곳: (책, 그 책에서의 장 번호)"""
        if not self._alone and n in (self._meta().get("solo") or []):
            return self._solo(n), 1
        return self, n

    def _reread_staves(self, n: int, ctx, img, timeout_sec: int = 600) -> bool:
        """[v11.20] Audiveris가 덧줄을 오선으로 잡은 쪽이면 덧줄을 지운 그림으로 그 쪽만 다시 읽는다. 다시 읽었으면 True"""
        from omr_bridge import true_staves as ts
        meta, vec = self._meta(), ctx.get("vectors")
        if self._alone or not vec or n in (meta.get("staves_checked") or []):
            return False
        bad = ts.wrong(ctx.get("staff_groups"), vec)
        meta["staves_checked"] = sorted(set(meta.get("staves_checked") or []) | {n})
        self._save_meta(meta)
        if not bad or n in (meta.get("solo") or []):
            return False
        import cv2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        keep = self.dir / f"sheet{n}.first.mxl"
        shutil.copyfile(self.mxl(n), keep)
        try:
            self._process_solo(n, timeout_sec, frame=ts.erase_ledgers(gray, vec, ctx.get("glyphs")))
            from omr_bridge.merge import build_ctx
            h, w = gray.shape[:2]
            now = ts.wrong(build_ctx(str(self._solo(n).omr), self.mxl(n), w, h, 1.0, sheet=1).ctx.get("staff_groups"), vec)
        except Exception:
            now = bad
        if now < bad:
            meta = self._meta()
            meta["restaff"] = sorted(set(meta.get("restaff") or []) | {n})
            self._save_meta(meta)
            keep.unlink()
            return True
        os.replace(keep, self.mxl(n))                         # 나아지지 않았으면 처음 결과로
        meta = self._meta()
        meta["solo"] = [q for q in meta.get("solo") or [] if q != n]
        self._save_meta(meta)
        return False

    def _process_solo(self, n: int, timeout_sec: int, frame=None):
        import cv2
        self.prepare()
        job = self._solo(n)
        if frame is not None:                                 # [v11.20] 고친 그림으로
            shutil.rmtree(job.dir, ignore_errors=True)
            job.dir.mkdir(parents=True, exist_ok=True)
            if not cv2.imwritemulti(str(job.tif), [frame], [cv2.IMWRITE_TIFF_COMPRESSION, 5]):
                raise RuntimeError(f"{n}페이지 그림을 저장하지 못했습니다")
            job._save_meta({"done": [], "crops": [[0, 0]]})
        job.dir.mkdir(parents=True, exist_ok=True)
        if not job.tif.exists():
            ok, im = cv2.imreadmulti(str(self.tif), start=n - 1, count=1, flags=cv2.IMREAD_GRAYSCALE)
            if not ok or not im or not cv2.imwritemulti(str(job.tif), [im[0]], [cv2.IMWRITE_TIFF_COMPRESSION, 5]):
                raise RuntimeError(f"{n}페이지 그림을 따로 떼어 내지 못했습니다")
            job._save_meta({"done": [], "crops": [[0, 0]]})
        job.process_sheet(1, timeout_sec=timeout_sec)
        shutil.copyfile(job.mxl(1), self.mxl(n))
        meta = self._meta()
        meta["solo"] = sorted(set(meta.get("solo") or []) | {n})
        meta["done"] = sorted(set(meta.get("done") or []) | {n})
        self._save_meta(meta)

    def process_sheet(self, n: int, timeout_sec: int = 600):
        """n번째 장을 인식한다(앞 장들이 끝나 있어야 한다). 실패하면 RuntimeError."""
        if self.is_done(n):
            return
        if not self._alone and self.n_pages > 1:
            if n > 1 and set(self._meta().get("solo") or []) - set(self._meta().get("restaff") or []):           # 앞에서 이미 책이 깨졌다 — 바로 따로 읽는다
                return self._process_solo(n, timeout_sec)
            try:
                return self._process_in_book(n, timeout_sec)
            except RuntimeError as ex:
                try:
                    return self._process_solo(n, timeout_sec)
                except RuntimeError as ex2:
                    raise RuntimeError(f"{ex}\n--- 이 쪽만 따로 읽은 결과 ---\n{ex2}") from ex
        return self._process_in_book(n, timeout_sec)

    def _process_in_book(self, n: int, timeout_sec: int = 600):
        from omr_bridge.audiveris_runner import find_audiveris_bin
        env = os.environ.copy()
        env["LANG"] = env["LC_ALL"] = "C.utf8"
        self.prepare()
        stale = self.dir / "book.mxl"
        if stale.exists():
            stale.unlink()                               # 이번 실행의 내보내기만 쓰도록
        src = str(self.tif) if (n == 1 or not self.omr.exists()) else str(self.omr)
        from omr_bridge import ocr_data
        cmd = [find_audiveris_bin(), "-batch"] + ocr_data.apply(env, []) + \
            ["-sheets", str(n), "-save", "-export", "-output", str(self.dir), "--", src]   # [v3.20] 글자 인식
        log = self.dir / f"sheet{n}.log"
        from omr_bridge.audiveris_runner import jvm_env, log_tail
        jvm_env(env)                                     # [v3.61] 자바 메모리 한도를 넉넉히
        with open(log, "w", encoding="utf-8") as lf:
            from omr_bridge.audiveris_runner import outside_python as _op
            with _op():
                _run_tree(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_sec, env=env)
        try:
            from omr_bridge.audiveris_runner import scan_log_events as _sle
            _sle(log, f"p{n}")                               # [v6.82] 단계 시간 초과 등 기록
        except Exception:
            pass
        self._retry_known_failures(n, src, log, env, timeout_sec)      # [v10.90]
        # [v4.54] 빔 두께를 Audiveris가 못 쟀으면(16분 겹빔이 이음줄·8분 빔으로 읽힘) 우리가 재서 이 장만 다시
        from omr_bridge.audiveris_runner import beam_retry_option, _gray_of
        if (self.dir / "book.mxl").exists() and self._sheet_in_omr(n):
            opt = beam_retry_option(log, _gray_of(str(self.tif), n - 1))
            if opt:
                (self.dir / "book.mxl").unlink()
                src2 = str(self.tif) if n == 1 else str(self.omr)
                cmd2 = [find_audiveris_bin(), "-batch"] + ocr_data.apply(env, []) + opt + \
                    (["-force", "-step", "PAGE"] if n > 1 else []) + \
                    ["-sheets", str(n), "-save", "-export", "-output", str(self.dir), "--", src2]
                with open(log, "a", encoding="utf-8") as lf:
                    lf.write(f"\n[sprouty] beam retry {opt[-1]}\n")
                    lf.flush()
                    with _op():
                        _run_tree(cmd2, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_sec, env=env)
        out_mxl = self.dir / "book.mxl"
        two = not out_mxl.exists() and self._sheet_in_omr(n) and "{Score 2}" in log.read_text(encoding="utf-8", errors="replace")
        if not out_mxl.exists() and (two or list(self.dir.glob("book.mvt*.mxl"))):      # [v11.10] 둘로 나누다 내보내기까지 실패한 것도(Gestillte Sehnsucht 5쪽)
            # [v10.10] 들여쓴 줄(D.S. 뒤·코다 등)을 새 악장으로 보고 악보를 둘로 나눠 내보냈다 → 들여쓰기를 무시하고 이 장만 다시
            for q in self.dir.glob("book.mvt*.mxl"):
                q.unlink()
            src3 = str(self.tif) if n == 1 else str(self.omr)
            cmd3 = [find_audiveris_bin(), "-batch"] + ocr_data.apply(env, []) + \
                ["-constant", "org.audiveris.omr.sheet.ProcessingSwitches.indentations=false"] + \
                (["-force", "-step", "PAGE"] if n > 1 else []) + \
                ["-sheets", str(n), "-save", "-export", "-output", str(self.dir), "--", src3]
            with open(log, "a", encoding="utf-8") as lf:
                lf.write("\n[sprouty] movement retry (indentations=false)\n")
                lf.flush()
                with _op():
                    _run_tree(cmd3, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_sec, env=env)
        if not out_mxl.exists() or not self._sheet_in_omr(n):
            raise RuntimeError(f"{n}페이지 인식에 실패했습니다(로그: {log})\n--- 기록 끝 ---\n"
                               + log_tail(log, 30, 2500))
        shutil.copyfile(out_mxl, self.mxl(n))
        from omr_bridge import lost_measures
        lost_measures.restore(self.omr, self.mxl(n), log, n)      # [v11.20] 마디가 빠진 채면 verify()가 책이 어긋났다고 보아 매번 다시 인식했다
        meta = self._meta()
        meta.setdefault("done", [])
        if n not in meta["done"]:
            meta["done"].append(n)
        self._save_meta(meta)

    def _retry_known_failures(self, n, src, log, env, timeout_sec):
        """[v10.90] 원인을 아는 Audiveris 실패는 그 원인만 풀고 한 번 더 한다.
        1) 기둥을 정렬하다 "Comparison method violates its general contract": 자바의 예전 정렬 방식으로 다시
        2) "this.sequences is null": 글자 모양 하나가 속이 빈 채 저장돼 제 파일을 다시 못 읽는다 → 빈 줄을 채워 넣고 내보내기만 다시
        3) [v11.30] "No system found": 마지막 쪽의 아주 짧은 줄(마디 하나)은 오선으로 치지 않는다 → 짧은 오선도 받게 해 다시
        4) [v11.30] "Denominator is zero": 글자·잡티를 잇단 숫자로 잘못 보고 길이 계산이 깨진다 → 그 자리를 지운 그림으로 다시
           (잇단음표는 PDF 글꼴에서 우리가 따로 읽는다)"""
        if (self.dir / "book.mxl").exists() or list(self.dir.glob("book.mvt*.mxl")):
            return
        from omr_bridge.audiveris_runner import find_audiveris_bin, outside_python
        from omr_bridge import ocr_data
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        env = dict(env)
        if "Comparison method violates" in text:
            env["JAVA_TOOL_OPTIONS"] = (env.get("JAVA_TOOL_OPTIONS") or "") + " -Djava.util.Arrays.useLegacyMergeSort=true"
            extra = ["-force", "-step", "PAGE"] if n > 1 else []
            why = "legacy sort"
        elif "this.sequences" in text and self._sheet_in_omr(n) and fill_empty_runs(self.omr, n):
            src, extra, why = str(self.omr), [], "empty run-table"
        elif "No system found" in text:
            grid = "org.audiveris.omr.sheet.grid."
            extra = ["-constant", grid + "LinesRetriever.minStaffLength=5",
                     "-constant", grid + "ClustersRetriever.minClusterLengthRatio=0.05"] + (["-force", "-step", "PAGE"] if n > 1 else [])
            why = "short staves"
        elif "Denominator is zero" in text and self.n_pages == 1:
            return self._retry_without_tuplets(log, env, timeout_sec)
        else:
            return
        cmd = [find_audiveris_bin(), "-batch"] + ocr_data.apply(env, []) + extra + \
            ["-sheets", str(n), "-save", "-export", "-output", str(self.dir), "--", src]
        with open(log, "a", encoding="utf-8") as lf:
            lf.write(f"\n[sprouty] retry: {why}\n")
            lf.flush()
            with outside_python():
                _run_tree(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_sec, env=env)

    def _retry_without_tuplets(self, log, env, timeout_sec, rounds=3):
        """[v11.30] 실패한 인식이 남긴 .omr에서 잇단 숫자 후보 자리를 찾아 지우고 다시 읽는다"""
        import cv2
        from omr_bridge.audiveris_runner import find_audiveris_bin, outside_python
        from omr_bridge import ocr_data
        ok, ims = cv2.imreadmulti(str(self.tif), flags=cv2.IMREAD_GRAYSCALE)
        if not ok or len(ims) != 1:
            return
        img = ims[0].copy()
        for _ in range(rounds):
            boxes = tuplet_boxes(self.omr, 1)
            if not boxes:
                return
            for x, y, w, h in boxes:
                img[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = 255
            if not cv2.imwritemulti(str(self.tif), [img], [cv2.IMWRITE_TIFF_COMPRESSION, 5]):
                return
            self.omr.unlink()
            cmd = [find_audiveris_bin(), "-batch"] + ocr_data.apply(env, []) + \
                ["-sheets", "1", "-save", "-export", "-output", str(self.dir), "--", str(self.tif)]
            with open(log, "a", encoding="utf-8") as lf:
                lf.write(f"\n[sprouty] retry: erase {len(boxes)} tuplet candidates\n")
                lf.flush()
                with outside_python():
                    _run_tree(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_sec, env=env)
            if (self.dir / "book.mxl").exists():
                return

    def _sheet_in_omr(self, n: int) -> bool:
        if not self.omr.exists():
            return False
        with zipfile.ZipFile(self.omr) as z:
            return f"sheet#{n}/sheet#{n}.xml" in z.namelist()

    # ------------------------------------------------------------ 페이지 그림·문서
    def picture_size(self, n: int):
        jb_, n = self._where(n)
        with zipfile.ZipFile(jb_.omr) as z:
            root = ET.fromstring(z.read(f"sheet#{n}/sheet#{n}.xml"))
        pic = root.find(".//picture")
        return int(pic.get("width")), int(pic.get("height"))

    def page_image(self, n: int):
        """n번째 페이지 그림(BGR) — Audiveris에 넘긴 TIFF의 그 장과 같은 그림."""
        import cv2
        from omr_bridge.document_adapter import _imread_unicode
        self.prepare()
        img = _imread_unicode(str(self.dir / f"page{n}.png"))
        return img

    def crop_of(self, n: int):
        c = self._meta().get("crops", [])
        return tuple(c[n - 1]) if n - 1 < len(c) else (0, 0)

    def page_doc(self, n: int):
        """n번째 페이지의 DocumentResult(한 페이지 경로와 같은 모양)."""
        from omr_bridge.merge import build_ctx
        from omr_bridge.document_adapter import DocumentResult, PageInfo, attach_pdf_text
        img = self.page_image(n)
        h, w = img.shape[:2]
        jb_, sn_ = self._where(n)
        from omr_bridge import lost_measures
        lost_measures.restore(jb_.omr, self.mxl(n), jb_.dir / f"sheet{sn_}.log", sn_)      # [v11.20]
        mr = build_ctx(str(jb_.omr), self.mxl(n), w, h, 1.0, sheet=sn_)
        ctx = mr.ctx
        ctx["_omr_path"] = str(jb_.omr)
        ctx["image_clean"] = np.zeros((h, w), dtype=np.uint8)
        warns = []
        if ctx.get("staves"):
            x0, y0 = self.crop_of(n)
            attach_pdf_text(ctx, {"pdf": str(self.pdf), "page": n - 1, "dpi": self.dpi(), "x0": x0, "y0": y0}, warns)
            if self._reread_staves(n, ctx, img):
                return self.page_doc(n)
        info = PageInfo(index=n - 1, n_systems=len(ctx.get("staves", [])) // 5, dy_norm=0.0,
                        dy_orig=0, h_orig=h, key=ctx["recognition"]["key"],
                        time_signature=ctx["recognition"]["time_signature"])
        w2 = list(mr.warnings)
        if w2:
            w2 = [f"{n}페이지: 인식-좌표 결합 시 {len(w2)}건의 불일치"] + w2[:3]
        return DocumentResult(stacked_bgr=img, ctx=ctx, pages=[info], warnings=warns + w2)

    def logical_parts(self, n: int):
        """n번째 장의 줄(시스템)마다 보표별 논리 파트 번호(0부터) 목록. 없으면 None."""
        jb_, n = self._where(n)
        try:
            with zipfile.ZipFile(jb_.omr) as z:
                root = ET.fromstring(z.read("book.xml"))
        except Exception:
            return None
        for sh in root.findall("sheet"):
            if int(sh.get("number", 0)) != n:
                continue
            out = []
            for sysel in sh.iter("system"):
                staves = []
                for part in sysel.findall("part"):
                    lid = int(part.get("logical-id", "1")) - 1
                    staves += [lid] * max(1, len(part.findall("staff-configuration")))
                out.append(staves)
            return out
        return None


# --------------------------------------------------------------------- 이어 붙이기
class BookState:
    """한 곡으로 이어 붙인 결과(편집기가 그대로 쓴다)."""

    def __init__(self):
        self.score = None
        self.notes, self.header_items = [], []
        self.title_credits = {}
        self.barlines, self.barline_types = {}, {}
        self.by_sys = []
        self.staff_groups, self.staff_left, self.staff_clefs, self.staff_parts = {}, {}, {}, {}
        self.part_names = []
        self.pages = []                 # PageInfo (dy_orig = 이어 붙인 좌표의 페이지 위쪽)
        self.page_sizes = []            # (w, h)
        self.warnings = []

    @property
    def total_h(self):
        return sum(h for _w, h in self.page_sizes)


def carry_time(state):
    """[v4.20] 지금까지 이은 악보 끝의 박자 (beats, beat_type) — 다음 페이지를 만들 때 build_page(carry_time=)로 넘긴다.
    아직 아무 페이지도 없거나 박자를 모르면 None."""
    sc = getattr(state, "score", None)
    if sc is None or not getattr(sc, "time_sig_known", True):
        return None
    t = (sc.beats, sc.beat_type)
    for m in sc.measures:
        if m.time_sig_change:
            t = tuple(m.time_sig_change)
    t = _Meter(getattr(sc, "_tail_meter", None) or t)
    t.staff = getattr(sc, "_staff_ts_end", None)
    return t


class _Meter(tuple):
    """(분자, 분모) + [v11.0] 보표마다 박자가 다르면 staff = {보표: (분자, 분모)}"""
    staff = None


def _shift_janggu(b, dy):
    """장구 네모 칸 하나의 세로 좌표를 dy만큼 옮긴 사본."""
    x0, y0, x1, y1 = b["rect"]
    items = []
    for it in b.get("items") or []:
        k = it[0]
        it = list(it)
        if k in ("ring", "ring_line"):
            it[2] += dy
            if k == "ring_line":
                it[5] += dy
                it[6] += dy
        elif k == "bar":
            it[2] += dy
            it[4] += dy
        elif k in ("dot", "raw"):
            it[2] += dy
        items.append(tuple(it))
    out = dict(b)
    out["rect"] = (x0, y0 + dy, x1, y1 + dy)
    out["items"] = items
    return out


def append_page(state: BookState, pm, page_no: int, page_size, sys_logical=None):
    """페이지 모델(pm)을 곡(state) 끝에 잇는다. 좌표는 앞 페이지 높이만큼 아래로, 줄·마디 번호는 이어서."""
    from omr_bridge.document_adapter import PageInfo
    w, h = page_size
    dy = state.total_h
    L = len(state.by_sys)
    M = len(state.score.measures) if state.score is not None else 0
    sc = pm.score
    sc._page_header_x = dict(getattr(sc, "header_x", None) or {})
    for k_ in ("_glyphs", "_vectors", "_exact", "_staff_meter"):                          # [v11.0] 쪽을 짓는 동안만 쓰는 자료: 남겨 두면 되돌리기·저장이 무거워진다
        if getattr(sc, k_, None) is not None:
            setattr(sc, k_, None)
    # ---- 파트: 시트 기준 번호 → 곡 전체 논리 번호
    names_local = list(getattr(sc, "part_names", None) or [])
    pmap = {}
    for line, parts in pm.staff_parts.items():
        logi = sys_logical[line] if sys_logical and line < len(sys_logical) else None
        if logi and len(logi) == len(parts):
            for lp, gp in zip(parts, logi):
                pmap.setdefault(lp, gp)
    if not pmap:
        pmap = {lp: lp for parts in pm.staff_parts.values() for lp in parts}
    for lp, gp in pmap.items():
        while len(state.part_names) <= gp:
            state.part_names.append("")
        if not state.part_names[gp] and lp < len(names_local):
            state.part_names[gp] = names_local[lp]
    # ---- 조표·박자표가 앞 페이지와 이어지는지
    first = min(sc.measures, key=lambda m: m.number) if sc.measures else None
    if state.score is not None and first is not None:
        prev_key = state.score.key_at(state.score.measures[-1].number)
        if first.key_change is None and sc.fifths != prev_key:
            first.key_change = sc.fifths
        prev_t = (state.score.beats, state.score.beat_type)
        for m in state.score.measures:
            if m.time_sig_change:
                prev_t = m.time_sig_change
        if first.time_sig_change is None and getattr(sc, "time_sig_known", True) \
                and not getattr(sc, "ts_header_inferred", False) \
                and (sc.beats, sc.beat_type) != prev_t:            # [v3.63] 박자표 없는 페이지는 앞 박자 그대로
            # [v4.20] ts_header_inferred: 페이지 머리에 박자표가 없어 마디 길이로 짐작한 것 — 앞 박자를 잇는다
            first.time_sig_change = (sc.beats, sc.beat_type)
    # ---- 좌표·번호 옮기기
    for m in sc.measures:
        m.number += M
        m.system += L
        m.page = page_no
        for e in m.elements:
            _shift_el(e, dy)
            if getattr(e, "half_arcs", None):                # [v10.02]
                e.half_arcs = [dict(h, curve=tuple(v + dy if i % 2 else v for i, v in enumerate(h["curve"])),
                                    poly=[(px, py + dy) for px, py in h["poly"]] if h.get("poly") else None) for h in e.half_arcs]
        if getattr(m, "unexplained_heads", None) is None:
            m.unexplained_heads = {}
    for hp in getattr(sc, "hairpins", []):
        if hp.y is not None:
            hp.y += dy
    for gl in (getattr(sc, "glissandos", None) or []):     # [v8.10] 물결 글리산도 원본 높이
        gl["y1"] += dy
        gl["y2"] += dy
        if gl.get("shape"):                              # [v10.02] 둘째 쪽부터 물결 모양이 첫 쪽에 그려졌다
            gl["shape"] = [([(px, py + dy) for px, py in pts], hole) for pts, hole in gl["shape"]]
    for ot in (getattr(sc, "ottavas", None) or []):        # [v10.40] 옥타브 표시도 둘째 쪽부터 옮겨 잇는다
        ot["y"] += dy
    for pd_ in (getattr(sc, "pedals", None) or []):        # [v11.0] 페달도(둘째 쪽부터 통째로 빠졌다)
        for k_ in ("y1", "y2"):
            if pd_.get(k_) is not None:
                pd_[k_] += dy
    for m_ in sc.measures:                               # [v2.54] 볼타 원본 높이
        if getattr(m_, "ending_ys", None):
            m_.ending_ys = [y_ + dy for y_ in m_.ending_ys]
        if getattr(m_, "ending_src", None):               # [v9.50] 볼타 번호·이동 기호·붙임표·가사 글자도 둘째 쪽부터 옮긴다
            m_.ending_src = dict(m_.ending_src, y=m_.ending_src["y"] + dy)
        if getattr(m_, "nav", None):
            m_.nav = [dict(nv, y=nv["y"] + dy) if nv.get("y") is not None else nv for nv in m_.nav]
    for a in getattr(sc, "arcs", []):                    # [v2.30] 원본 곡선
        for k in ("src_poly", "src_poly_a", "src_poly_b"):   # [v10.90] 줄을 넘는 반쪽도
            if getattr(a, k, None):
                setattr(a, k, [(px, py + dy) for px, py in getattr(a, k)])
        for k in ("src_curve", "src_curve_a", "src_curve_b"):
            cv = getattr(a, k, None)
            if cv:
                x1, y1, c1x, c1y, c2x, c2y, x2, y2 = cv
                setattr(a, k, (x1, y1 + dy, c1x, c1y + dy, c2x, c2y + dy, x2, y2 + dy))
    blobs = {}
    for q in getattr(sc, "suggestions", None) or []:
        q["measure"] += M
        _shift_el(q["element"], dy)
        blobs[id(q["blob"])] = q["blob"]
    for b in getattr(sc, "ink_blobs", None) or []:
        blobs[id(b)] = b
    import re as _re
    for q in getattr(sc, "suggestions", None) or []:
        q["text"] = _re.sub(r"^\d+마디", f"{q['measure']}마디", q["text"])   # 페이지 안 번호 → 곡 번호
    for b in blobs.values():                       # 제안과 미인식 목록이 같은 덩어리를 공유한다 — 한 번만 옮긴다
        x0, y0, x1, y1 = b["box"]
        b["box"] = (x0, y0 + dy, x1, y1 + dy)
        if b.get("line") is not None:
            b["line"] += L
        if b.get("measure") is not None:
            b["measure"] += M
    for it in pm.header_items:
        it["y"] = it["y"] + dy
    _ut = list(getattr(sc, "unread_text", None) or [])        # [v8.32] 못 읽은 그림 글자 자리도 곡 좌표로
    for it in _ut:
        it["y"] = it["y"] + dy
    # [v6.60] 줄 번호로 적어 둔 것들(대괄호 줄·줄머리 세로줄)도 곡 전체 줄 번호로 옮겨 잇는다 — 예전에는 2쪽부터
    # 대괄호가 빠졌다(천 개의 바람이 되어·첫눈 오는 날 만나자)
    br_new = {int(l) + L for l in (getattr(sc, "bracket_systems", None) or ())}
    sl_new = getattr(sc, "system_lines", None)
    br_old = set(getattr(state.score, "bracket_systems", None) or ()) if state.score is not None else set()
    st_new = {int(l) + L: v for l, v in (getattr(sc, "staff_tail", None) or {}).items()}      # [v6.74]
    st_old = dict(getattr(state.score, "staff_tail", None) or {}) if state.score is not None else {}
    # ---- [v7.42] 한 줄 타악기 오선·장구 네모 칸·긴 대괄호·줄 머리 세로선(gugak)도 곡 좌표로 옮겨 잇는다 — 전에는
    # 여러 페이지 악보에서 통째로 빠졌다(쾌지나칭칭나네). 그림 픽셀 좌표에 '앞 페이지 높이 ÷ 배율'을 더한다.
    g_ek = float(getattr(sc, "extra_scale", 1.0) or 1.0)
    g_dy = dy / g_ek if g_ek else dy
    g_jb = [_shift_janggu(b, g_dy) for b in (getattr(sc, "janggu_boxes", None) or [])]
    g_lb = [(b[0], b[1] + g_dy, b[2] + g_dy) + tuple(b[3:]) for b in (getattr(sc, "long_brackets", None) or [])]
    g_sl = [(b[0], b[1] + g_dy, b[2] + g_dy) for b in (getattr(sc, "system_lines", None) or [])]
    g_pc = []
    for p_ in (getattr(sc, "perc", None) or []):
        p2 = dict(p_)
        for k_ in ("y", "staff_bot"):
            if p2.get(k_) is not None:
                p2[k_] = p2[k_] + g_dy
        p2["dy_song"] = float(p_.get("dy_song", 0.0)) + dy
        g_pc.append(p2)
    # ---- 곡에 잇기
    if state.score is not None and state.score is not sc:
        state.score.unread_text = list(getattr(state.score, "unread_text", None) or []) + _ut
    if state.score is None:
        state.score = sc
        state.score.arcs = list(sc.arcs)
        state.score.hairpins = list(getattr(sc, "hairpins", []))
        state.score.suggestions = list(getattr(sc, "suggestions", None) or [])
        state.score.ink_blobs = list(getattr(sc, "ink_blobs", None) or [])
        state.title_credits = pm.title_credits
    else:
        state.score.measures += sc.measures
        state.score._staff_ts_end = getattr(sc, "_staff_ts_end", None)
        state.score._tail_meter = getattr(sc, "_tail_meter", None)
        state.score.arcs += sc.arcs
        state.score.hairpins += getattr(sc, "hairpins", [])
        state.score.glissandos = list(getattr(state.score, "glissandos", None) or []) + \
            list(getattr(sc, "glissandos", None) or [])
        state.score.pedals = list(getattr(state.score, "pedals", None) or []) + list(getattr(sc, "pedals", None) or [])
        state.score.ottavas = list(getattr(state.score, "ottavas", None) or []) + list(getattr(sc, "ottavas", None) or [])
        state.score.suggestions = list(getattr(state.score, "suggestions", None) or []) + \
            list(getattr(sc, "suggestions", None) or [])
        state.score.ink_blobs = list(getattr(state.score, "ink_blobs", None) or []) + \
            list(getattr(sc, "ink_blobs", None) or [])
    if g_jb or g_lb or g_sl or g_pc or state.score is sc:
        if state.score is sc:
            state.score.janggu_boxes, state.score.long_brackets = g_jb, g_lb
            state.score.system_lines, state.score.perc = g_sl, g_pc
        else:
            state.score.janggu_boxes = list(getattr(state.score, "janggu_boxes", None) or []) + g_jb
            state.score.long_brackets = list(getattr(state.score, "long_brackets", None) or []) + g_lb
            state.score.system_lines = list(getattr(state.score, "system_lines", None) or []) + g_sl
            state.score.perc = list(getattr(state.score, "perc", None) or []) + g_pc
        if not getattr(state.score, "extra_scale", None):
            state.score.extra_scale = g_ek
    state.score.bracket_systems = br_old | br_new
    st_old.update(st_new)
    state.score.staff_tail = st_old
    for line in sorted(pm.staff_groups):
        state.staff_groups[line + L] = [[v + dy for v in ys] for ys in pm.staff_groups[line]]
    for line, v in pm.staff_left.items():
        state.staff_left[line + L] = v
    hx = getattr(state.score, "header_x", None)
    if hx is None or state.score is sc:
        state.score.header_x = hx = {} if state.score is not sc else dict()
    for line, v in (getattr(sc, "_page_header_x", None) or {}).items():
        hx[line + L] = v
    for line, v in pm.staff_clefs.items():
        state.staff_clefs[line + L] = list(v)
    for line, v in pm.staff_parts.items():
        state.staff_parts[line + L] = [pmap.get(p, p) for p in v]
    for line, v in pm.barlines.items():
        state.barlines[line + L] = list(v)
    for line, v in pm.barline_types.items():
        state.barline_types[line + L] = dict(v)
    state.by_sys += [[v + dy for v in ys] for ys in pm.by_sys]
    state.header_items += pm.header_items
    # 안내 문구 속 마디 번호도 페이지 안 번호 → 곡 번호
    state.notes += [f"{page_no}페이지: " + _re.sub(r"(\d+)마디", lambda mo: f"{int(mo.group(1)) + M}마디", n)
                    for n in pm.notes]
    state.warnings += pm.warnings
    state.pages.append(PageInfo(index=page_no - 1, n_systems=len(pm.by_sys), dy_norm=0.0,
                                dy_orig=dy, h_orig=h))
    state.page_sizes.append((w, h))
    s = state.score
    renumber_endings(s)
    from .source_shapes import fix_volta_runs
    fix_volta_runs(s)                                    # [v9.70] 쪽을 넘어 이어지는 볼타까지
    s.staff_parts, s.staff_clefs = state.staff_parts, state.staff_clefs
    s.part_names = state.part_names
    s.unexplained_heads = {}
    for m in s.measures:
        for sn, c in (getattr(m, "unexplained_heads", None) or {}).items():
            s.unexplained_heads[(m.number, sn)] = c
    return state


def _shift_el(e, dy):
    if e.src_bbox:
        x, y, w, h = e.src_bbox
        e.src_bbox = (x, y + dy, w, h)
    if getattr(e, "src_stem", None):                     # [v2.30] 원본 기둥·빔
        sx_, t_, b_ = e.src_stem
        e.src_stem = (sx_, t_ + dy, b_ + dy)
    if getattr(e, "src_beams", None):
        e.src_beams = [(a, b + dy, c, d_ + dy, h) for a, b, c, d_, h in e.src_beams]
    for ly in (getattr(e, "lyrics", None) or {}).values():
        if ly.get("y") is not None:
            ly["y"] += dy
    if getattr(e, "dynamic", None) and e.dynamic.get("y") is not None:
        e.dynamic = dict(e.dynamic, y=e.dynamic["y"] + dy)
    if getattr(e, "harmony", None) and e.harmony.get("y") is not None:     # [v3.00] 코드 원본 높이
        e.harmony = dict(e.harmony, y=e.harmony["y"] + dy)
    if getattr(e, "harmony2", None) and e.harmony2.get("y") is not None:   # [v10.30] 둘째 코드도 — 빠뜨려 2쪽 이후의 것이 1쪽에 찍혔다
        e.harmony2 = dict(e.harmony2, y=e.harmony2["y"] + dy)


def renumber_endings(score):
    """[v2.00 볼타 번호] Audiveris는 꺾쇠는 잘 읽지만 안의 작은 숫자는 자주 틀린다("교회" 40마디 '2.'를
    1로). 음악 규칙대로 고친다: 앞 볼타 뒤에 되돌이(:|)가 있었고 이번 볼타 번호가 앞 번호보다 크지 않으면
    앞 번호 + 1. 되돌이 없이 새 볼타가 나오면 새로 센다."""
    last, rep_since = None, False
    ms = sorted(score.measures, key=lambda m: m.number)
    i = 0
    while i < len(ms):
        m = ms[i]
        if m.ending:
            j = i
            while j + 1 < len(ms) and ms[j + 1].ending == m.ending:
                j += 1
            num = m.ending
            if last is not None and rep_since and num <= last:
                num = last + 1
                for k in range(i, j + 1):
                    ms[k].ending = num
            last, rep_since = num, False
            if ms[j].end_barline == "repeat_end":
                rep_since = True
            i = j + 1
            continue
        if m.end_barline == "repeat_end":
            rep_since = True
        i += 1
