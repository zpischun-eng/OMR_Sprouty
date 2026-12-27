# omr_bridge/tempo_marks.py
# ---------------------------------------------------------------------------
# [v6.83] 그림으로만 찍힌 메트로놈 빠르기 표시(♩ = 80)를 찾는다.
# PDF 글자 층에 없는 빠르기 표시(노래로 배우는 음악사: 곡 중간의 ♩=80·♩=100·♩=72·♩=96·♩=130)는 지금까지
# 읽지 못해 편집 악보에서 빠졌고, 그 안의 작은 음표 머리가 '빠진 음표' 제안(주황 원)으로 잘못 뜨기도 했다.
#
# 찾는 법(보표 위 5칸 안): 작은 검은(또는 빈) 타원 머리 + 위로 뻗은 기둥 → 그 오른쪽 2칸 안의 '='(짧은 가로 획 둘)
# → 그 오른쪽의 숫자 덩어리를 Tesseract(숫자만)로 읽는다. 셋 다 맞아야 받는다(Tesseract가 없으면 찾지 않는다).
# ---------------------------------------------------------------------------
import os
import subprocess
import tempfile

import cv2
import numpy as np

NOTE_CHAR = {"q": "♩", "h": "\U0001D15E", "e": "♪"}


def _ocr_digits(img):
    from omr_bridge import ocr_data
    t = ocr_data.find_tesseract()
    if not t:
        return ""
    exe, tess = t
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        pad = 12
        big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        h = big.shape[0]
        if h < 60:
            big = cv2.resize(big, None, fx=60.0 / h, fy=60.0 / h, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(path, big)
        env = dict(os.environ)
        env["TESSDATA_PREFIX"] = tess
        cp = subprocess.run([exe, path, "stdout", "--psm", "7", "-l", "eng", "-c",
                             "tessedit_char_whitelist=0123456789"],
                            capture_output=True, timeout=20, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return "".join(ch for ch in cp.stdout.decode("utf-8", "ignore") if ch.isdigit())
    except Exception:
        return ""
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def find(gray, staff_tops, il):
    """gray: 인식 그림(회색), staff_tops: 각 줄 첫 보표 맨 윗줄 y 목록. → [{x0, x1, y, h, text, note_box}]."""
    H, W = gray.shape[:2]
    out = []
    bw = (gray < 150).astype(np.uint8)
    for top in staff_tops:
        y0, y1 = int(max(0, top - 10.0 * il)), int(max(0, top - 0.3 * il))
        if y1 - y0 < il * 2:
            continue
        band = bw[y0:y1]
        n, lab, st, cen = cv2.connectedComponentsWithStats(band, connectivity=8)
        comps = [(st[i, 0], st[i, 1], st[i, 2], st[i, 3], st[i, 4]) for i in range(1, n)]
        for (x, y, w, h, a) in comps:
            # 기둥 달린 작은 머리: 높이 2~3.6칸, 폭 0.6~1.5칸, 아래쪽에 머리(아래 1/3의 폭이 위쪽보다 넓다)
            if not (1.9 * il <= h <= 3.8 * il and 0.55 * il <= w <= 1.6 * il):
                continue
            sub = band[y:y + h, x:x + w]
            low = sub[int(h * 0.7):]
            upp = sub[:int(h * 0.5)]
            if low.sum(axis=1).max() < 0.55 * il or upp.sum(axis=1).max() > 0.45 * il:
                continue
            head_cy = y + h - 0.35 * il
            # '=': 머리 오른쪽 2.2칸 안, 머리 높이 근처의 납작한 가로 획 둘
            eqs = [c for c in comps if x + w <= c[0] <= x + w + 2.2 * il and 0.4 * il <= c[2] <= 1.4 * il
                   and c[3] <= 0.3 * il and abs(c[1] + c[3] / 2.0 - head_cy) <= 0.8 * il]
            if len(eqs) < 2:
                continue
            eqs.sort(key=lambda c: c[1])
            e1, e2 = eqs[0], eqs[-1]
            if abs(e1[0] - e2[0]) > 0.3 * il or not (0.15 * il <= e2[1] - e1[1] <= 0.7 * il):
                continue
            ex1 = max(e1[0] + e1[2], e2[0] + e2[2])
            # 숫자: '=' 오른쪽 1.5칸 안에서 시작해 이어진 덩어리들(높이 0.8~2칸)
            digs = sorted([c for c in comps if c[0] >= ex1 and 0.6 * il <= c[3] <= 2.2 * il and c[2] <= 1.6 * il
                           and abs(c[1] + c[3] / 2.0 - head_cy) <= 1.2 * il], key=lambda c: c[0])
            run, edge = [], ex1
            for c in digs:
                if c[0] - edge > (1.5 if not run else 0.6) * il:
                    break
                run.append(c)
                edge = c[0] + c[2]
            if not run or len(run) > 3:
                continue
            dx0, dx1 = min(c[0] for c in run), max(c[0] + c[2] for c in run)
            dy0, dy1 = min(c[1] for c in run), max(c[1] + c[3] for c in run)
            txt = _ocr_digits(gray[y0 + dy0:y0 + dy1, dx0:dx1])
            if not txt or not (30 <= int(txt) <= 260):
                continue
            hollow = (sub[int(h * 0.75):, :].mean() < 0.35)
            note = NOTE_CHAR["h" if hollow else "q"]
            hh = (dy1 - dy0)
            out.append({"kind": "tempo", "x0": float(x), "x1": float(dx1), "y": float(y0 + (dy0 + dy1) / 2.0),
                        "h": float(hh), "text": f"{note} = {txt}", "src": "ink",
                        "note_box": (float(x), float(y0 + y), float(x + w), float(y0 + y + h))})
    return out
