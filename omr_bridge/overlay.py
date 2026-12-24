"""[v10.0] 겹쳐 보기 — 원본과 편집 악보를 한 장으로 겹친 그림, 그리고 그 그림을 모은 PDF.

비교는 일괄 검증(verify.diff_page)과 같은 계산을 쓴다: 편집 화면에서 본 색과 보고서·PDF의 색이 늘 같다.
내부에서는 색이 아니라 번호(SAME·TEXT·MISS·EXTRA)만 다루고, 색은 PALETTE 한 곳에서만 정한다."""
import io
import re
import struct
import zlib
from pathlib import Path

import numpy as np

# 픽셀 종류 번호
BLANK, SAME, TEXT, MISS, EXTRA = 0, 1, 2, 3, 4
# 번호 → 색(RGB). 같은 잉크는 흐린 회색, 원본에만 빨강, 편집 악보에만 파랑, 글자(글꼴 차이)는 연한 주황
PALETTE = ((255, 255, 255), (190, 190, 190), (255, 200, 150), (230, 0, 0), (0, 60, 230))
RING = (225, 0, 160)                                       # 차이 덩어리를 두르는 네모(작은 점도 멀리서 보이게)


# ------------------------------------------------------------------ 겹침 그림
def index_image(masks):
    """verify.diff_page의 마스크 → 픽셀 종류 번호 그림(uint8)."""
    a, b, miss, extra, text = masks
    idx = np.zeros(a.shape, np.uint8)
    idx[a | b] = SAME
    idx[text] = TEXT
    idx[miss] = MISS
    idx[extra] = EXTRA
    return idx


def rgb_image(idx):
    return np.array(PALETTE, np.uint8)[idx]


def page_data(score, layout, orig_gray, staff_groups, sx, sy, page_dy=0.0, header_items=None, page_no=1, book=False):
    """편집 화면의 지금 페이지를 비교할 자료로 만든다. 반환 verify.PageData(finish에 넘긴다).
    layout은 화면에 그린 배치 그대로 쓴다(고친 내용이 바로 비교된다)."""
    import copy
    from score import layout as sl, render as sr
    from omr_bridge import verify as vf
    h, w = orig_gray.shape[:2]
    lay = sl.page_view(layout, page_dy) if book else copy.copy(layout)
    lay.no_measure_numbers = True
    img, lm = sr.render(lay, w, h, F=1, return_margin=True, lyric_y_off=page_dy)
    ren = np.array(img.convert("L").crop((lm, 0, lm + w, h)))
    il = vf._il_of(staff_groups, sy)
    boxes = [(mb.measure.number, mb.measure.system, mb.bbox[0], mb.bbox[2]) for mb in layout.measure_boxes]
    pd = vf.PageData(page_no, orig_gray, ren, vf._staves_from_groups(staff_groups, sy, page_dy, h) if book
                     else vf._staves_from_groups(staff_groups, sy), il, boxes,
                     vf._harmony_boxes(score, il, sx, sy, page_dy, h, header_items))
    return pd


def finish(pd):
    """비교 계산(오래 걸리는 부분 — 악보 자료를 만지지 않으므로 뒤에서 돌려도 된다)."""
    from omr_bridge import verify as vf
    res = vf.diff_full(pd)
    return index_image(res["_masks"]), res["blobs"]


# ------------------------------------------------------------------ 저장(팔레트 PNG — 한 쪽에 수십 KB)
def save_png(path, idx):
    from PIL import Image
    im = Image.fromarray(idx, "P")
    im.putpalette([v for c in PALETTE for v in c])
    buf = io.BytesIO()
    im.save(buf, "PNG", bits=4, compress_level=9)
    with open(path, "wb") as f:                           # 한글 경로에서도 저장되게
        f.write(buf.getvalue())


def _png_parts(data):
    """팔레트 PNG를 풀지 않고 PDF에 그대로 넣을 조각으로: (폭, 높이, 비트, 팔레트, 압축 자료)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("PNG가 아닙니다")
    pos, idat, pal, head = 8, [], b"", None
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            pal = body
        elif kind == b"IDAT":
            idat.append(body)
        pos += 12 + n
    w, h, bits, ctype, _c, _f, inter = head
    if ctype != 3 or inter:
        raise ValueError("팔레트 PNG가 아닙니다")
    return w, h, bits, pal, b"".join(idat)


# ------------------------------------------------------------------ PDF 쓰기
class _Pdf:
    """그림 쪽만 담는 작은 PDF 쓰개 — 곡이 수백 개여도 메모리에 쌓지 않고 바로 파일에 쓴다."""

    def __init__(self, path):
        self.f = open(path, "wb")
        self.off = {}
        self.n = 2                                          # 1 = Catalog, 2 = Pages
        self.pages = []
        self.f.write(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n")

    def new_id(self):
        self.n += 1
        return self.n

    def obj(self, body, oid=None, stream=None):
        oid = oid or self.new_id()
        self.off[oid] = self.f.tell()
        self.f.write(b"%d 0 obj\n" % oid)
        if stream is not None:
            self.f.write(b"<< " + body + b" /Length %d >>\nstream\n" % len(stream))
            self.f.write(stream)
            self.f.write(b"\nendstream")
        else:
            self.f.write(body)
        self.f.write(b"\nendobj\n")
        return oid

    def palette_image(self, png):
        w, h, bits, pal, idat = _png_parts(png)
        oid = self.obj(b"/Type /XObject /Subtype /Image /Width %d /Height %d /BitsPerComponent %d /ColorSpace "
                       b"[/Indexed /DeviceRGB %d <%s>] /Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 1 "
                       b"/BitsPerComponent %d /Columns %d >>"
                       % (w, h, bits, len(pal) // 3 - 1, pal.hex().encode(), bits, w), stream=idat)
        return oid, w, h

    def jpeg_image(self, data, w, h):
        return self.obj(b"/Type /XObject /Subtype /Image /Width %d /Height %d /BitsPerComponent 8 /ColorSpace /DeviceRGB "
                        b"/Filter /DCTDecode" % (w, h), stream=data), w, h

    def gray_image(self, pil):
        im = pil.convert("L")
        return self.obj(b"/Type /XObject /Subtype /Image /Width %d /Height %d /BitsPerComponent 8 /ColorSpace /DeviceGray "
                        b"/Filter /FlateDecode" % im.size, stream=zlib.compress(im.tobytes(), 9)), im.width, im.height

    def rgb_image(self, pil):
        im = pil.convert("RGB")
        return self.obj(b"/Type /XObject /Subtype /Image /Width %d /Height %d /BitsPerComponent 8 /ColorSpace /DeviceRGB "
                        b"/Filter /FlateDecode" % im.size, stream=zlib.compress(im.tobytes(), 9)), im.width, im.height

    def page(self, pw, ph, images, ops=b"", links=()):
        """images: [(물체 번호, x, y, 폭, 높이)] — PDF 좌표(왼쪽 아래 기준). links: [(상자, 갈 쪽 번호)] — 끝에 잇는다."""
        s = b"".join(b"q %.2f 0 0 %.2f %.2f %.2f cm /I%d Do Q\n" % (w, h, x, y, o) for o, x, y, w, h in images) + ops
        c = self.obj(b"/Filter /FlateDecode", stream=zlib.compress(s))
        pid = self.new_id()
        self.pages.append((pid, pw, ph, [i[0] for i in images], c, list(links)))
        return len(self.pages) - 1

    def close(self, outline, title):
        """outline: [(제목, 쪽 순번, [아래 항목들])]"""
        def text(s):
            return b"<FEFF" + s.encode("utf-16-be").hex().encode() + b">"
        for pid, pw, ph, ims, c, links in self.pages:
            an = b""
            if links:
                an = b" /Annots [" + b" ".join(
                    b"<< /Type /Annot /Subtype /Link /Border [0 0 0] /Rect [%.1f %.1f %.1f %.1f] /Dest [%d 0 R /Fit] >>"
                    % (*box, self.pages[to][0]) for box, to in links) + b"]"
            self.obj(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Contents %d 0 R /Resources << /XObject << %s >> >>%s >>"
                     % (pw, ph, c, b" ".join(b"/I%d %d 0 R" % (i, i) for i in ims), an), oid=pid)
        self.obj(b"<< /Type /Pages /Count %d /Kids [%s] >>"
                 % (len(self.pages), b" ".join(b"%d 0 R" % p[0] for p in self.pages)), oid=2)
        root = self.new_id()

        def write(items, parent):
            ids = [self.new_id() for _ in items]
            for k, (t, p, kids) in enumerate(items):
                extra = b""
                if kids:
                    first, last = write(kids, ids[k])
                    extra = b" /First %d 0 R /Last %d 0 R /Count %d" % (first, last, -len(kids))
                if k:
                    extra += b" /Prev %d 0 R" % ids[k - 1]
                if k + 1 < len(ids):
                    extra += b" /Next %d 0 R" % ids[k + 1]
                self.obj(b"<< /Title %s /Parent %d 0 R /Dest [%d 0 R /Fit]%s >>"
                         % (text(t), parent, self.pages[p][0], extra), oid=ids[k])
            return ids[0], ids[-1]
        ol = b""
        if outline:
            first, last = write(outline, root)
            self.obj(b"<< /Type /Outlines /First %d 0 R /Last %d 0 R /Count %d >>" % (first, last, len(outline)), oid=root)
            ol = b" /Outlines %d 0 R /PageMode /UseOutlines" % root
        self.obj(b"<< /Type /Catalog /Pages 2 0 R%s >>" % ol, oid=1)
        info = self.obj(b"<< /Title %s /Producer (OMR_Sprouty) >>" % text(title))
        xref = self.f.tell()
        ids = sorted(self.off)
        self.f.write(b"xref\n0 1\n0000000000 65535 f \n")
        for oid in ids:
            self.f.write(b"%d 1\n%010d 00000 n \n" % (oid, self.off[oid]))
        self.f.write(b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (max(ids) + 1, info, xref))
        self.f.close()


# ------------------------------------------------------------------ 일괄 검증 결과 → PDF
SCOPE_ALL, SCOPE_DIFF = "all", "diff"                      # 모든 곡 / 차이가 있는 곡만
A4 = (595.28, 841.89)
_MARGIN, _HEAD = 18.0, 26.0


def _natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def song_order(items):
    """(차이가 있는 곡들 — 심한 순서, 완전히 같은 곡들 — 파일 이름 순서, 인식에 실패한 곡들)."""
    ok = [it for it in items if it.get("status") == "ok"]

    def bad(it):
        return len(it.get("bad_measures") or []), len(it.get("suspect_measures") or []), len(it.get("blobs") or [])
    diff = sorted((it for it in ok if any(bad(it))), key=lambda it: (tuple(-v for v in bad(it)), _natural(it["file"])))
    same = sorted((it for it in ok if not any(bad(it))), key=lambda it: _natural(it["file"]))
    return diff, same, sorted((it for it in items if it.get("status") != "ok"), key=lambda it: _natural(it["file"]))


def _name(it):
    return re.sub(r"\.(pdf|png|jpe?g|tiff?|bmp)$", "", it["file"], flags=re.I)


def _note(it):
    t = []
    if it.get("bad_measures"):
        t.append("틀린 마디 " + ", ".join(str(m) for m in it["bad_measures"][:12]))
    if it.get("suspect_measures"):
        t.append("확인할 마디 " + ", ".join(str(m) for m in it["suspect_measures"][:12]))
    n = len(it.get("blobs") or [])
    t.append(f"다른 곳 {n}군데" if n else "원본과 같음")
    return " · ".join(t)


def _fit(d, text, font, width):
    if d.textlength(text, font=font) <= width:
        return text
    while text and d.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def _cover(pdf, items, lists, app_version, when, rows, first):
    """표지와 '차이가 있는 곡' 목록(누르면 그 곡으로). rows = [(이름, 설명, 쪽 순번)] — 쪽 순번은 표지 뒤에서 센 것."""
    from PIL import Image, ImageDraw
    from score.render import _font_ko
    S = 3.0                                                 # 216dpi
    W, H = int(A4[0] * S), int(A4[1] * S)
    f = {k: _font_ko(int(v * S)) for k, v in (("t", 20), ("b", 11), ("s", 9))}
    per1, per = 38, 50
    chunks = [rows[:per1]] + [rows[i:i + per] for i in range(per1, len(rows), per)]
    shift = len(chunks)
    diff, same, fail = lists
    for ci, ch in enumerate(chunks):
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        x, y = int(40 * S), int(40 * S)
        if ci == 0:
            d.text((x, y), "겹쳐 보기 — 일괄 검증", font=f["t"], fill="black")
            y += int(32 * S)
            d.text((x, y), f"콩나물지기 v{app_version} · {when} · {len(items)}곡 — 다른 곳이 있는 곡 {len(diff)} · "
                           f"원본과 같은 곡 {len(same)}" + (f" · 인식 실패 {len(fail)}" if fail else ""), font=f["b"], fill="#333")
            y += int(26 * S)
            for k, t in ((SAME, "같음"), (MISS, "원본에만 있음"), (EXTRA, "편집 악보에만 있음"), (TEXT, "글자(글꼴 차이)")):
                d.rectangle((x, y, x + int(12 * S), y + int(12 * S)), fill=PALETTE[k])
                d.text((x + int(16 * S), y - int(1 * S)), t, font=f["b"], fill="#333")
                x += int(16 * S + d.textlength(t, font=f["b"]) + 18 * S)
            d.rectangle((x, y, x + int(12 * S), y + int(12 * S)), outline=RING, width=int(1.2 * S))
            d.text((x + int(16 * S), y - int(1 * S)), "다른 곳 표시", font=f["b"], fill="#333")
            x, y = int(40 * S), y + int(34 * S)
            d.text((x, y), "다른 곳이 있는 곡 (누르면 그 곡으로 갑니다)" if rows else "다른 곳이 있는 곡이 없습니다",
                   font=f["b"], fill="black")
            y += int(22 * S)
        links = []
        for name, note, p in ch:
            pg = str(p + shift + 1)
            nw = d.textlength(note, font=f["s"])
            d.text((x, y), _fit(d, name, f["s"], W - 2 * x - nw - 70 * S), font=f["s"], fill="#1a3fae")
            d.text((W - x - 34 * S - nw, y), note, font=f["s"], fill="#555")
            d.text((W - x - d.textlength(pg, font=f["s"]), y), pg, font=f["s"], fill="black")
            y1 = A4[1] - (y / S)
            links.append(((x / S, y1 - 13, A4[0] - x / S, y1 + 2), p + shift))
            y += int(15.5 * S)
        oid, _w, _h = pdf.rgb_image(im)
        pdf.page(*A4, [(oid, 0, 0, *A4)], links=links)
    return shift


def export_pdf(out_dir, pdf_path, items, app_version="", when="", scope=SCOPE_ALL, progress=None, cancelled=None):
    """일괄 검증 결과 폴더의 겹침 그림을 모두 모아 PDF 하나로. 앞에 표지·차이 목록, 곡마다 책갈피.
    반환 {"path", "songs", "pages", "missing"(그림이 없는 쪽 수), "old"(예전 그림을 쓴 쪽 수)}. 멈추면 None."""
    import os
    from PIL import Image, ImageDraw
    from score.render import _font_ko
    out_dir, pdf_path = Path(out_dir), Path(pdf_path)
    lists = song_order(items)
    diff, same, _fail = lists
    songs = diff + (same if scope == SCOPE_ALL else [])
    rows, k = [], 0
    for it in songs:
        if it in diff:
            rows.append((_name(it), _note(it), k))
        k += max(1, it.get("pages") or 1)
    tmp = pdf_path.with_name(pdf_path.name + ".part")
    pdf = _Pdf(tmp)
    missing = old = 0
    try:
        base = _cover(pdf, items, lists, app_version, when, rows, 0)
        ol_diff, ol_same = [], []
        n_diff = len(diff)
        for si, it in enumerate(songs):
            if cancelled and cancelled():
                pdf.f.close()
                os.remove(tmp)
                return None
            if progress:
                progress(si, len(songs), it["file"])
            start = len(pdf.pages)
            np_ = max(1, it.get("pages") or 1)
            for p in range(1, np_ + 1):
                blobs = [b for b in it.get("blobs") or [] if b.get("page") == p]
                strip = Image.new("L", (int((A4[0] - 2 * _MARGIN) * 3), int(_HEAD * 3)), 255)
                d = ImageDraw.Draw(strip)
                fn, fs = _font_ko(33), _font_ko(25)
                right = (_note(it) if p == 1 else (f"이 쪽 {len(blobs)}군데" if blobs else "")) + (f"   {p}/{np_}쪽" if np_ > 1 else "")
                rw = d.textlength(right, font=fs)
                d.text((0, 8), _fit(d, _name(it), fn, strip.width - rw - 40), font=fn, fill=0)
                d.text((strip.width - rw, 14), right, font=fs, fill=90)
                sid, _sw, _sh = pdf.gray_image(strip)
                images = [(sid, _MARGIN, A4[1] - _MARGIN - _HEAD, A4[0] - 2 * _MARGIN, _HEAD)]
                ops, got = b"", None
                png, jpg = out_dir / "overlay" / f"{it['id']}_p{p}.png", out_dir / "pages" / f"{it['id']}_p{p}.jpg"
                if png.exists():
                    got = pdf.palette_image(png.read_bytes())
                elif jpg.exists():                          # v10.0 전에 검증한 곡(그림이 작고 네모 표시 없음)
                    data = jpg.read_bytes()
                    with Image.open(io.BytesIO(data)) as j:
                        got = pdf.jpeg_image(data, *j.size)
                    old += 1
                if got is None:
                    missing += 1
                else:
                    oid, w, h = got
                    aw, ah = A4[0] - 2 * _MARGIN, A4[1] - 2 * _MARGIN - _HEAD
                    s = min(aw / w, ah / h)
                    x0, y1 = (A4[0] - w * s) / 2, A4[1] - _MARGIN - _HEAD
                    images.append((oid, x0, y1 - h * s, w * s, h * s))
                    if png.exists() and blobs:
                        ops = b"q %.3f %.3f %.3f RG 1.1 w\n" % tuple(v / 255.0 for v in RING)
                        for b in blobs:
                            ops += b"%.2f %.2f %.2f %.2f re S\n" % (
                                x0 + b["x"] * s - 4, y1 - (b["y"] + b["h"]) * s - 4, b["w"] * s + 8, b["h"] * s + 8)
                        ops += b"Q\n"
                pdf.page(*A4, images, ops)
            (ol_diff if si < n_diff else ol_same).append((_name(it), start, []))
        outline = [("표지", 0, [])]
        if ol_diff:
            outline.append((f"다른 곳이 있는 곡 ({len(ol_diff)})", ol_diff[0][1], ol_diff))
        if ol_same:
            outline.append((f"원본과 같은 곡 ({len(ol_same)})", ol_same[0][1], ol_same))
        pdf.close(outline, f"콩나물지기 겹쳐 보기 v{app_version}")
        os.replace(tmp, pdf_path)
    except BaseException:
        try:
            pdf.f.close()
            os.remove(tmp)
        except OSError:
            pass
        raise
    assert base >= 1
    return {"path": str(pdf_path), "songs": len(songs), "pages": len(pdf.pages), "missing": missing, "old": old}


def load_items(out_dir):
    """결과 폴더 items/의 곡별 결과 — 마지막 보고서(summary.csv)에 든 곡만."""
    import csv
    import json
    out_dir = Path(out_dir)
    ids = None
    try:
        with open(out_dir / "summary.csv", encoding="utf-8-sig", newline="") as f:
            ids = {r["id"] for r in csv.DictReader(f)}
    except (OSError, KeyError):
        pass
    out = []
    for p in sorted((out_dir / "items").glob("*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                it = json.load(f)
        except (OSError, ValueError):
            continue
        if ids is None or it.get("id") in ids:
            out.append(it)
    return out
