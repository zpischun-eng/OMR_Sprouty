"""[v7.40] '원본 그대로' 표시 — 원본 표기 자체가 박자와 맞지 않는 마디(성가 469번 4.5박 마디, 낭송 마디, 단락 끝 마디 등)를
사람이 편집기에서 표시하면, 같은 PC에서 그 악보를 다시 열거나 일괄 검증할 때도 박자 검사·틀린 마디 집계에서 뺀다.

보관: 사용자 캐시의 source_marks.json — {파일 내용 지문(sha1): {"name": 파일 이름, "measures": [마디 번호…]}}.
파일 내용으로 찾으므로 같은 악보를 다른 폴더(편집용 C:, 일괄 검증용 D:)에 두어도 같은 표시가 쓰인다.
.sprouty 편집 파일에도 마디마다 함께 저장된다(Measure.source_as_is).
"""
import hashlib
import json
import os
import threading

_LOCK = threading.Lock()
_KEY_MEMO = {}


def _store_path():
    from omr_bridge.paths import user_cache_root
    return user_cache_root() / "source_marks.json"


def file_key(path):
    path = str(path)
    try:
        st = os.stat(path)
    except OSError:
        return None
    mk = (path, st.st_size, int(st.st_mtime))
    if mk in _KEY_MEMO:
        return _KEY_MEMO[mk]
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    k = h.hexdigest()
    _KEY_MEMO[mk] = k
    return k


def _load():
    p = _store_path()
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def get(path):
    k = file_key(path)
    if not k:
        return []
    with _LOCK:
        return sorted(int(n) for n in (_load().get(k) or {}).get("measures", []))


def set_marks(path, numbers):
    k = file_key(path)
    if not k:
        return False
    with _LOCK:
        d = _load()
        nums = sorted({int(n) for n in numbers})
        if nums:
            d[k] = {"name": os.path.basename(str(path)), "measures": nums}
        else:
            d.pop(k, None)
        p = _store_path()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = str(p) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=1)
            os.replace(tmp, p)
            return True
        except OSError:
            return False


def apply(path, score):
    """보관된 표시를 악보 마디에 붙인다. 붙인 마디 번호 목록."""
    nums = set(get(path))
    out = []
    for m in getattr(score, "measures", []) or []:
        if m.number in nums:
            m.source_as_is = True
            out.append(m.number)
    return out
