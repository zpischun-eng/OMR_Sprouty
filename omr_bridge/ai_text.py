# omr_bridge/ai_text.py
# ---------------------------------------------------------------------------
# [v6.00] AI 글자 읽기 — Claude API 연결·설정·상태·캐시 (docs/AI_글자인식_설계.md)
#   역할 분담: '무슨 글자인가'는 AI, '어디에 있나'는 콩나물지기(text_locator.py). AI는 좌표를 정하지 않는다.
#   음표·기호는 AI가 건드리지 않는다. AI가 없으면(꺼짐·키 없음·차단) 예전과 똑같이 동작한다.
# 내부 키(저장·비교용)와 화면 문구는 나눈다 — 문구는 LABEL_KO에서만 꺼낸다.
# 새 의존성 없음(표준 라이브러리 urllib).
# ---------------------------------------------------------------------------
import base64
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request

from omr_bridge import ai_key

SCHEMA = "sprouty.text_extract.v1"
API_URL = "https://api.anthropic.com/v1/messages"
MODELS_URL = "https://api.anthropic.com/v1/models?limit=1"
API_VERSION = "2023-06-01"

# 상태 키
AV_OFF, AV_NO_KEY, AV_LOCKED, AV_UNREACHABLE, AV_INVALID, AV_READY = (
    "off", "no_key", "locked", "unreachable", "invalid_key", "ready")
JOB_IDLE, JOB_RUNNING, JOB_DONE, JOB_PARTIAL, JOB_FAILED, JOB_CACHED = (
    "idle", "running", "done", "partial", "failed", "cached")
CREDIT_ROLES = ("lyricist", "composer", "arranger", "transcriber", "performer", "translator")
FIELD_SOURCE = ("ai", "pdf_text", "audiveris", "filename", "user")
LINE_STATUS = ("ok", "adjusted", "mismatch", "not_found")
# 모델: 내부 키 → API 모델 이름(여기 한 곳에서만 바꾼다. 설정의 model_id가 있으면 그것을 쓴다)
MODELS = {"fast": "claude-haiku-5-5", "balanced": "claude-sonnet-5-5", "best": "claude-opus-5-5"}
DEFAULT_MODEL = "balanced"

LABEL_KO = {
    "av.off": "AI 꺼짐", "av.no_key": "AI 키 없음", "av.locked": "AI 암호문 필요",
    "av.unreachable": "AI 연결 안 됨", "av.invalid_key": "AI 키 확인", "av.ready": "AI 준비됨",
    "job.running": "AI 글자 읽는 중…", "job.done": "AI 글자 완료", "job.cached": "AI 글자 완료(저장분)",
    "job.partial": "AI 확인 필요", "job.failed": "AI 실패",
    "role.lyricist": "작사", "role.composer": "작곡", "role.arranger": "편곡", "role.transcriber": "채보",
    "role.performer": "노래", "role.translator": "번역",
    "source.ai": "AI", "source.pdf_text": "PDF", "source.user": "직접",
    "model.fast": "빠름·저렴", "model.balanced": "기본", "model.best": "정밀",
    "tip.off": "설정에서 AI 글자 읽기가 꺼져 있습니다",
    "tip.no_key": "이 프로그램에는 AI 키가 들어 있지 않습니다",
    "tip.locked": "암호문을 넣으면 AI가 제목·작사·작곡·가사·기타 코드를 읽어 줍니다",
    "tip.unreachable": "AI 서버에 연결하지 못했습니다 — 학교망에서 막혀 있을 수 있습니다",
    "tip.invalid_key": "AI 키가 받아들여지지 않았습니다(키가 바뀌었거나 한도를 넘었을 수 있습니다)",
    "tip.ready": "악보를 열면 AI가 글자(제목·작사·작곡·가사·기타 코드)를 읽습니다",
}


def label(key: str) -> str:
    return LABEL_KO.get(key, key)


# ---------------------------------------------------------------- 설정(사용자 폴더)
_lock = threading.Lock()
_settings = None
_key = None                      # 풀린 키(메모리에만)
_state = {"availability": None, "job": JOB_IDLE, "detail": ""}
_listeners = []
no_requests = False              # True면 저장분만 쓴다(일괄 검증 — 수백 곡을 한꺼번에 API로 보내지 않는다)


def _root():
    from omr_bridge.paths import user_cache_root
    return user_cache_root()


def _settings_path():
    return _root() / "ai_settings.json"


def settings() -> dict:
    global _settings
    if _settings is None:
        d = {"enabled": True, "auto": True, "model": DEFAULT_MODEL, "model_id": "", "pw": "", "requests": 0}
        try:
            d.update(json.loads(_settings_path().read_text(encoding="utf-8")))
        except Exception:
            pass
        _settings = d
    return _settings


def save_settings(**kw):
    s = settings()
    s.update(kw)
    try:
        p = _settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


def _mask(text: str, undo=False) -> str:
    """암호문을 설정 파일에 그대로 두지 않기 위한 가림(암호화가 아님 — 이 PC의 사용자 폴더에만 있다)."""
    try:
        pad = hashlib.sha256(b"sprouty-ai-pass").digest()
        raw = base64.b64decode(text) if undo else text.encode("utf-8")
        out = bytes(b ^ pad[i % len(pad)] for i, b in enumerate(raw))
        return out.decode("utf-8") if undo else base64.b64encode(out).decode("ascii")
    except Exception:
        return ""


def model_id() -> str:
    s = settings()
    return (s.get("model_id") or "").strip() or MODELS.get(s.get("model"), MODELS[DEFAULT_MODEL])


# ---------------------------------------------------------------- 상태
def on_change(fn):
    _listeners.append(fn)


def _set(**kw):
    _state.update(kw)
    for fn in list(_listeners):
        try:
            fn(dict(_state))
        except Exception:
            pass


def state() -> dict:
    return dict(_state)


def set_job(job, detail=""):
    _set(job=job, detail=detail)


def api_key():
    """쓸 수 있는 키(없으면 None). 환경 변수 SPROUTY_AI_KEY는 개발·시험용."""
    global _key
    if _key:
        return _key
    import os
    if os.environ.get("SPROUTY_AI_KEY"):
        _key = os.environ["SPROUTY_AI_KEY"].strip()
        return _key
    pw = _mask(settings().get("pw") or "", undo=True)
    if pw:
        _key = ai_key.unlock(pw)
    return _key


def try_passphrase(passphrase: str) -> bool:
    """암호문으로 키를 풀어 본다. 맞으면 이 PC에 기억한다."""
    global _key
    k = ai_key.unlock(passphrase)
    if not k:
        return False
    _key = k
    save_settings(pw=_mask(passphrase.strip()))
    _set(availability=None)
    return True


def forget_passphrase():
    global _key
    _key = None
    save_settings(pw="")
    _set(availability=AV_LOCKED if ai_key.has_blob() else AV_NO_KEY)


def availability(probe=False) -> str:
    """지금 상태 키. probe=True면 서버에 짧게 물어본다(백그라운드 스레드에서 부를 것)."""
    import os
    if not settings().get("enabled", True):
        av = AV_OFF
    elif not ai_key.has_blob() and not os.environ.get("SPROUTY_AI_KEY"):
        av = AV_NO_KEY
    elif not api_key():
        av = AV_LOCKED
    elif probe:
        av = _probe()
    else:
        av = _state.get("availability")
        if av not in (AV_READY, AV_UNREACHABLE, AV_INVALID):
            av = AV_READY                      # 아직 물어보지 않았다 — 요청할 때 판가름
    if av != _state.get("availability"):
        _set(availability=av)
    return av


def _probe() -> str:
    req = urllib.request.Request(MODELS_URL, headers={"x-api-key": api_key(), "anthropic-version": API_VERSION})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return AV_READY if r.status == 200 else AV_UNREACHABLE
    except urllib.error.HTTPError as ex:
        return AV_INVALID if ex.code in (401, 403) else AV_UNREACHABLE
    except Exception:
        return AV_UNREACHABLE


def probe_async():
    threading.Thread(target=lambda: availability(probe=True), daemon=True).start()


# ---------------------------------------------------------------- 캐시
def _cache_dir():
    return _root() / "ai_cache"


def cache_key(images) -> str:
    h = hashlib.sha256(SCHEMA.encode("ascii"))
    for b in images:
        h.update(hashlib.sha256(b).digest())
    return h.hexdigest()[:32]


def cache_get(key: str):
    try:
        d = json.loads((_cache_dir() / f"{key}.json").read_text(encoding="utf-8"))
        return d if d.get("schema") == SCHEMA else None
    except Exception:
        return None


def cache_put(key: str, data: dict):
    try:
        _cache_dir().mkdir(parents=True, exist_ok=True)
        (_cache_dir() / f"{key}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def cache_stats():
    try:
        fs = list(_cache_dir().glob("*.json"))
        return len(fs), sum(f.stat().st_size for f in fs)
    except Exception:
        return 0, 0


def clear_cache():
    import shutil
    shutil.rmtree(_cache_dir(), ignore_errors=True)


# ---------------------------------------------------------------- 요청
_STR = {"type": "string"}
_NSTR = {"type": ["string", "null"]}
TOOL = {
    "name": "report_score_text",
    "description": "Report every piece of TEXT printed on this sheet-music page. Text only — never notes or symbols.",
    "input_schema": {
        "type": "object",
        "required": ["song_info", "systems"],
        "properties": {
            "song_info": {
                "type": "object",
                "properties": {
                    "title": _NSTR, "subtitle": _NSTR,
                    "credits": {"type": "array", "items": {
                        "type": "object", "required": ["role", "name"],
                        "properties": {"role": {"type": "string", "enum": list(CREDIT_ROLES)}, "name": _STR}}},
                    "credits_raw": {"type": "array", "items": _STR,
                                    "description": "credit lines exactly as printed, one string per printed line"},
                    "tempo_text": _NSTR,
                    "origin": {**_NSTR, "description": "e.g. '제주도 민요', 'French folk song'"},
                }},
            "musical_hints": {
                "type": "object",
                "properties": {
                    "time_signature": {"type": "object", "properties": {
                        "beats": {"type": "integer"}, "beat_type": {"type": "integer"}, "display": _STR}},
                    "key_fifths": {"type": ["integer", "null"]},
                }},
            "systems": {"type": "array", "items": {
                "type": "object", "required": ["index", "staves"],
                "properties": {
                    "index": {"type": "integer"},
                    "staves": {"type": "array", "items": {
                        "type": "object",
                        "properties": {
                            "chords": {"type": "array", "items": _STR},
                            "lyrics": {"type": "array", "items": {"type": "array", "items": _STR}},
                            "other_texts": {"type": "array", "items": {
                                "type": "object", "properties": {"text": _STR, "role": _STR}}},
                        }}},
                }}},
        }},
}

PROMPT = """You are reading the TEXT on one page of sheet music for a notation editor. \
Image 1 is the whole page. The following images are the systems of that page, top to bottom \
(image 2 = system 1, image 3 = system 2, ...). Staff counts per system: {staff_counts}.

Report with the report_score_text tool:
- song_info: title, subtitle, credits (role = lyricist/composer/arranger/transcriber/performer/translator; \
"작사·작곡 홍길동" gives two entries), credits_raw (each printed credit line as-is), tempo_text \
(tempo or 장단 name such as "자진모리장단", "Andante"; null if none), origin (e.g. "제주도 민요").{first_page}
- systems: one entry per system image, in order, index starting at 1. Each has `staves`: one entry per staff \
of that system, top to bottom (exactly the staff count given above; use empty lists for a staff without text).
  - lyrics: the lyric lines printed BELOW that staff, one array per verse line (top line first). \
Each array lists the syllables left to right. Korean: one Hangul syllable block per item. \
Other languages: one printed syllable per item, keeping a trailing hyphen ("Hap-", "py"). \
A printed extension dash or line counts as its own item "–". Skip verse numbers ("1.", "2)").
  - chords: the chord symbols printed ABOVE that staff, left to right, exactly as printed but in plain \
ASCII (use # and b for sharps/flats, e.g. "F#m7", "BbM7", "G/B", "Csus4", "C#dim"). No measure numbers, \
no rehearsal letters, no dynamics, no "N.C.".
  - other_texts: other words near that staff (section labels like "<메기는소리>", expression words). \
role is one of section_label, expression, navigation, other.
Rules: text only; never describe notes. Do not include measure numbers, page numbers or publisher marks. \
Never invent or auto-correct text: if a character is unreadable write "?". Keep the exact reading order."""


class AiError(Exception):
    def __init__(self, kind, msg=""):
        super().__init__(msg or kind)
        self.kind = kind            # "invalid_key" | "unreachable" | "failed"


def _post(body: dict, timeout=120):
    req = urllib.request.Request(
        API_URL, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"x-api-key": api_key(), "anthropic-version": API_VERSION, "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as ex:
        try:
            msg = json.loads(ex.read().decode("utf-8")).get("error", {}).get("message", "")
        except Exception:
            msg = ""
        if ex.code in (401, 403):
            raise AiError("invalid_key", msg)
        raise AiError("retry" if ex.code in (429, 500, 502, 503, 529) else "failed", f"{ex.code} {msg}")
    except AiError:
        raise
    except Exception as ex:
        raise AiError("unreachable", type(ex).__name__)


def request(images, staff_counts, first_page=True) -> dict:
    """images: PNG 바이트들(1쪽 전체, 그다음 줄(시스템) 띠들). 응답 JSON(dict)을 돌려준다. 실패하면 AiError."""
    if not api_key():
        raise AiError("invalid_key", "no key")
    content = [{"type": "text", "text": PROMPT.format(
        staff_counts=", ".join(f"system {i + 1}: {n}" for i, n in enumerate(staff_counts)),
        first_page="" if first_page else " This is a later page of the piece: song_info is usually empty.")}]
    for b in images:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                    "data": base64.b64encode(b).decode("ascii")}})
    body = {"model": model_id(), "max_tokens": 8000, "temperature": 0, "tools": [TOOL],
            "tool_choice": {"type": "tool", "name": TOOL["name"]},
            "messages": [{"role": "user", "content": content}]}
    last = None
    for attempt in range(2):
        try:
            res = _post(body)
            break
        except AiError as ex:
            last = ex
            if ex.kind == "failed" and "temperature" in str(ex) and "temperature" in body:
                body.pop("temperature")            # 온도 값을 받지 않는 모델
                continue
            if ex.kind in ("retry", "unreachable") and attempt == 0:
                time.sleep(2.0)
                continue
            if ex.kind == "invalid_key":
                _set(availability=AV_INVALID)
            elif ex.kind == "unreachable":
                _set(availability=AV_UNREACHABLE)
            raise AiError("failed" if ex.kind == "retry" else ex.kind, str(ex))
    else:
        raise last
    _set(availability=AV_READY)
    save_settings(requests=int(settings().get("requests") or 0) + 1)
    for blk in res.get("content") or []:
        if blk.get("type") == "tool_use" and blk.get("name") == TOOL["name"]:
            data = blk.get("input") or {}
            if isinstance(data.get("systems"), list):
                data["schema"] = SCHEMA
                data["model"] = body["model"]
                return data
    raise AiError("failed", "schema")
