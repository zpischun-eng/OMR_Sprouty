# sprouty_loading.py
# ---------------------------------------------------------------------------
# 콩나물지기 대기 화면 — 악보를 인식하는 동안 살아 있는 콩나물 음표를 보여 준다.
#
#   장면 세 가지를 섞는다(SCENE_* 키):
#     water  물 주는 오선   물방울이 떨어진 자리에서 콩나물이 돋고 오선이 떨린다
#     choir  콩나물 합창단  아는 가락대로 차례로 자라 파도처럼 폴짝인다
#     march  콩나물 행진    셋이 줄지어 걸으며 ♯·♭를 뛰어넘는다
#   인식이 끝나면 finish()로 다 함께 폴짝 뛴 뒤 악보를 연다.
#
#   그림 파일 없이 QPainter로만 그린다. 화면에 보이는 문구는 모두 TEXTS에만 두고,
#   코드에서는 언어와 무관한 키로만 구분한다.
#
# 미리 보기:  python sprouty_loading.py            (실제 속도)
#             python sprouty_loading.py --fast 4   (4배 빠르게)
# ---------------------------------------------------------------------------
from __future__ import annotations

import math
import random
import time

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

# ------------------------------------------------------------------ 조절하는 값
SCENE_WATER, SCENE_CHOIR, SCENE_MARCH = "water", "choir", "march"
DURATION = {SCENE_WATER: 12.0, SCENE_CHOIR: 12.0, SCENE_MARCH: 15.0}      # 장면 길이(초)
OPENING = (SCENE_WATER, SCENE_CHOIR, SCENE_CHOIR, SCENE_CHOIR, SCENE_CHOIR)   # 첫 1분
LOOP = (SCENE_MARCH, SCENE_WATER, SCENE_CHOIR, SCENE_CHOIR)               # 1분 뒤부터 되풀이

FRAME_MS = 33               # 약 30fps
HINT_FIRST_SEC = 10.0       # 처음에는 호출한 쪽의 안내를 이만큼 보여 준다
MESSAGE_SEC = 6.0           # 그다음 문구를 바꾸는 간격
FINALE_SEC = 1.2            # 마무리 인사 길이
FINALE_MIN_WAIT = 2.0       # 이보다 짧게 기다렸으면 마무리 인사 없이 바로 연다

# 가락: 오선에서의 자리(도=0, 레=1, … 라=5). 모두 오래된 전래·고전 가락이다.
MELODIES = {
    "twinkle": (0, 0, 4, 4, 5, 5, 4),
    "ode_to_joy": (2, 2, 3, 4, 4, 3, 2, 1),
    "butterfly": (4, 2, 2, 3, 1, 1),
    "frere_jacques": (0, 1, 2, 0, 0, 1, 2, 0),
    "little_lamb": (2, 1, 0, 1, 2, 2, 2),
}

# ------------------------------------------------------------------ 화면 문구
TEXTS = {
    "ko": {
        "elapsed": "{title}  {sec}초",
        "finale_title": "다 자랐습니다!",
        "finale_hint": "악보를 엽니다",
        "melody.twinkle": "♪ 작은 별",
        "melody.ode_to_joy": "♪ 환희의 송가",
        "melody.butterfly": "♪ 나비야",
        "melody.frere_jacques": "♪ 프레르 자크",
        "melody.little_lamb": "♪ 메리의 어린 양",
        "status.water": "콩나물에 물을 주고 있습니다…",
        "status.comb": "오선을 가지런히 고르고 있습니다…",
        "status.count": "콩나물 머리를 하나하나 세고 있습니다…",
        "status.sharp": "♯과 ♭을 제자리에 심고 있습니다…",
        "tip.next_error": "도움말: F3을 누르면 박자가 맞지 않는 다음 마디로 갑니다.",
        "tip.overlay": "도움말: F4를 누르면 원본과 편집 악보를 겹쳐 다른 곳만 색으로 볼 수 있습니다.",
        "tip.accidental": "도움말: 음을 고르고 A를 누르면 ♯ → ♭ → ♮ 순서로 바뀝니다.",
        "tip.pick_multi": "도움말: 빈 곳에서 끌면 상자 안의 음을 모두 고릅니다.",
        "tip.brush": "도움말: 원본에서 빠진 기호는 붓(B)으로 칠해 넣을 수 있습니다.",
        "tip.play": "도움말: Space를 누르면 악보를 소리로 들어 볼 수 있습니다.",
        "tip.help": "도움말: F1을 누르면 모든 기능과 단축키를 볼 수 있습니다.",
    },
}
LANG = "ko"
STATUS_KEYS = ("status.water", "status.comb", "status.count", "status.sharp")
TIP_KEYS = ("tip.next_error", "tip.overlay", "tip.accidental", "tip.pick_multi", "tip.brush", "tip.play", "tip.help")


def _text(key, **kw):
    s = TEXTS.get(LANG, TEXTS["ko"]).get(key) or TEXTS["ko"][key]
    return s.format(**kw) if kw else s


# ------------------------------------------------------------------ 색(로고에서 따옴)
C_LINE, C_HEAD, C_SHINE = QColor("#17492F"), QColor("#12805A"), QColor("#8FD3B0")
C_STEM, C_LEAF, C_ROOT = QColor("#6DB545"), QColor("#83C244"), QColor("#D9C79A")
C_STAFF, C_SIGN, C_DROP = QColor("#8FA595"), QColor("#4B5550"), QColor("#58AEDD")
C_SCENE, C_CARD = QColor("#FBF8EC"), QColor("#FFFFFF")
C_TITLE, C_HINT, C_DIM = QColor("#1c1c1f"), QColor("#6b7280"), QColor(20, 24, 33, 120)

SCENE_W, SCENE_H = 340.0, 130.0        # 장면은 이 좌표로 그리고 통째로 늘린다
STAFF_TOP, GAP = 52.0, 11.0


def _clamp(v, a=0.0, b=1.0):
    return a if v < a else b if v > b else v


def _ease(v):
    return 1 - (1 - _clamp(v)) ** 3


def _spring(v):
    """0→1로 튀어 오르며 자리 잡는다."""
    v = _clamp(v)
    return 1.0 if v >= 1 else 1 - math.cos(v * 7) * (1 - v) ** 2


def _pen(color, width):
    return QPen(color, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)


def _step_y(step):
    """도=0인 음자리의 세로 위치(도는 오선 아래 덧줄)."""
    return STAFF_TOP + 5 * GAP - step * GAP / 2


# ------------------------------------------------------------------ 그림 조각
def _leaf(p, x, y, angle, size):
    if size < 1:
        return
    p.save()
    p.translate(x, y)
    p.rotate(math.degrees(angle))
    path = QPainterPath(QPointF(0, 0))
    path.quadTo(size * .35, -size * .55, size, -size * .1)
    path.quadTo(size * .6, size * .4, 0, 0)
    p.setPen(_pen(C_LINE, 1.4))
    p.setBrush(C_LEAF)
    p.drawPath(path)
    p.restore()


def _sprout(p, x, y, grow, sway=0.0, walk=None):
    """콩나물 음표 하나. grow 0~1 자란 정도, sway 줄기 휨, walk 걸음 위상(None이면 서 있음)."""
    if grow < .02:
        return
    p.save()
    p.translate(x, y)
    p.setBrush(Qt.NoBrush)
    for i in (-1, 0, 1):                                    # 뿌리 = 다리
        m = 0.0 if walk is None else math.sin(walk + i * 2.1) * 4
        foot = 12 * _clamp(grow * 1.5) if walk is None else 15 - abs(m) * .4
        path = QPainterPath(QPointF(i * 4, 5))
        path.quadTo(i * 6 + m * .3, 10, i * 7 + m, foot)
        p.setPen(_pen(C_LINE, 4))
        p.drawPath(path)
        p.setPen(_pen(C_ROOT, 2))
        p.drawPath(path)
    h = 40 * grow
    tip = QPointF(11 + sway * 10, -h)
    stem = QPainterPath(QPointF(9, -2))
    stem.quadTo(QPointF(10 - sway * 3, -h * .5), tip)
    for color, width in ((C_LINE, 6.5), (C_STEM, 3.8)):
        p.setPen(_pen(color, width))
        p.drawPath(stem)
    f = _clamp((grow - .45) / .55)
    _leaf(p, tip.x(), tip.y(), .25 + sway * .5, 24 * f)
    _leaf(p, tip.x() - 1, tip.y() + 3, math.pi + .75 + sway * .4, 12 * f)
    z = _clamp(grow * 2)
    p.rotate(-20)
    p.setPen(_pen(C_LINE, 1.6))
    p.setBrush(C_HEAD)
    p.drawEllipse(QPointF(0, 0), 11.5 * z, 8.5 * z)
    p.setPen(Qt.NoPen)
    p.setBrush(C_SHINE)
    p.drawEllipse(QPointF(-2.6 * z, -4.4 * z), 3 * z, 1.5 * z)
    p.restore()


def _staff(p, offset=None):
    """오선. offset(x, 줄번호)이 있으면 그만큼 휘어 그린다."""
    p.setPen(_pen(C_STAFF, 1.1))
    p.setBrush(Qt.NoBrush)
    for i in range(5):
        y = STAFF_TOP + i * GAP
        if offset is None:
            p.drawLine(QPointF(12, y), QPointF(328, y))
            continue
        path = QPainterPath(QPointF(12, y + offset(12, i)))
        for x in range(16, 329, 4):
            path.lineTo(x, y + offset(x, i))
        p.drawPath(path)


def _ledger(p, x, step, dy=0.0):
    if step == 0:
        p.setPen(_pen(C_STAFF, 1.1))
        p.drawLine(QPointF(x - 17, _step_y(0) + dy), QPointF(x + 17, _step_y(0) + dy))


def _sign(p, x, y, sharp):
    p.setPen(_pen(C_SIGN, 2.4))
    p.setBrush(Qt.NoBrush)
    if sharp:
        for a, b, c, d in ((-3, -20, -3, 1), (4, -22, 4, -1), (-8, -12, 9, -15), (-8, -5, 9, -8)):
            p.drawLine(QPointF(x + a, y + b), QPointF(x + c, y + d))
        return
    path = QPainterPath(QPointF(x - 4, y - 24))
    path.lineTo(x - 4, y)
    path.quadTo(x + 9, y - 8, x + 4, y - 13)
    path.quadTo(x, y - 15, x - 4, y - 10)
    p.drawPath(path)


def _spots(melody):
    """가락의 음마다 (가로 위치, 음자리)."""
    n = len(melody)
    return [(34 + i * 266 / max(1, n - 1), s) for i, s in enumerate(melody)]


# ------------------------------------------------------------------ 장면
def _scene_choir(p, t, dur, melody, order):
    def wave(x, _i=0):
        return math.sin(x / 60 + t * 1.4) * 2.5
    _staff(p, wave)
    n, hop_at = len(melody), dur * .62
    gap = (hop_at - 2.4) / n
    for i, (x, step) in enumerate(_spots(melody)):
        k = _ease((t - .4 - i * gap) / 1.7)
        hop = max(0.0, math.sin((t - hop_at) * 5.5 - i * .7)) * 9 if t > hop_at else 0.0
        if k > 0:
            _ledger(p, x, step, wave(x))
        _sprout(p, x, _step_y(step) + wave(x) - hop, k, math.sin(t * 2.4 + i * .8) * .35 * k)


def _scene_water(p, t, dur, melody, order):
    spots = _spots(melody)
    gap = (dur - 4.5) / len(spots)
    hits = [(1 + n * gap, *spots[o]) for n, o in enumerate(order)]
    live = [(t - at, x) for at, x, _ in hits if 0 < t - at < 1.6]

    def shake(x, _i):
        return sum(math.sin(d * 22 - abs(x - a) / 9) * 4 * math.exp(-d * 3 - abs(x - a) / 45)
                   for d, a in live)
    _staff(p, shake if live else None)
    for n, (at, x, step) in enumerate(hits):
        d, y = t - at, _step_y(step)
        if d > 0:
            _ledger(p, x, step)
            _sprout(p, x, y, _spring(d / 1.3), math.sin(t * 2.2 + n) * .25)
        p.setPen(Qt.NoPen)
        p.setBrush(C_DROP)
        if -.55 < d <= 0:                                   # 떨어지는 물방울
            q = 1 + d / .55
            yy = -8 + (y + 4) * q * q
            path = QPainterPath(QPointF(x, yy - 11))
            path.quadTo(x + 7, yy, x, yy + 2)
            path.quadTo(x - 7, yy, x, yy - 11)
            p.drawPath(path)
        elif 0 < d < .4:                                    # 튀는 물
            for s in (-1, 1):
                p.drawEllipse(QPointF(x + s * (8 + d * 40), y - math.sin(d * 7.8) * 13), 2, 2)


def _scene_march(p, t, dur, melody, order):
    _staff(p)
    top, ground, run = STAFF_TOP, STAFF_TOP + 4 * GAP + 8, t * 55
    p.setPen(_pen(C_STAFF, 1.1))
    for b in range(3):                                      # 지나가는 마디줄
        x = 328 - (run + b * 158) % 474
        if x > 12:
            p.drawLine(QPointF(x, top), QPointF(x, top + 4 * GAP))
    signs = [(360 - (run + b * 200) % 400, b == 0) for b in (0, 1)]
    for x, sharp in signs:
        if 14 < x < 326:
            _sign(p, x, ground, sharp)
    enter = -190 * (1 - _ease(t / 2.2))                     # 왼쪽에서 들어와 오른쪽으로 나간다
    leave = 330 * _clamp((t - dur + 2.2) / 1.9) ** 2
    for n, (x, s) in enumerate(((160, 1.0), (112, .85), (66, .7))):
        x += enter + leave
        jump = max([0.0] + [1 - ((o - x - 3) / 38) ** 2 for o, _ in signs])
        p.save()
        p.translate(x, ground - 14 * s - jump * 34 - abs(math.sin(t * 7 + n)) * 2)
        p.scale(s, s)
        _sprout(p, 0, 0, 1, -.5 * jump if jump else math.sin(t * 7 + n) * .2,
                1.0 if jump else t * 12 + n)
        p.restore()


def _scene_finale(p, t):
    """마무리 인사: 다 함께 두 번 폴짝."""
    _staff(p)
    u = _clamp((t - .2) / (FINALE_SEC - .25))
    hop = abs(math.sin(u * 2 * math.pi)) * 15
    for i, (x, step) in enumerate(_spots(MELODIES["butterfly"])):
        _sprout(p, x, _step_y(step) - hop, _ease(t / .2), math.sin(t * 9 + i) * .3)


SCENES = {SCENE_WATER: _scene_water, SCENE_CHOIR: _scene_choir, SCENE_MARCH: _scene_march}


# ------------------------------------------------------------------ 대기 화면
class BusyOverlay(QWidget):
    """창 전체를 어둡게 덮어 입력을 막고, 가운데 카드에 콩나물 장면·경과 시간·안내를 보여 준다.

    start(title, hint) 보이기 / stop() 바로 닫기 / finish(then) 마무리 인사를 하고 닫은 뒤 then() 실행.
    """

    CARD_W, CARD_H, PAD = 420, 280, 16

    def __init__(self, parent, speed=1.0):
        super().__init__(parent)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.StrongFocus)
        self._speed = speed                                 # 미리 보기용 배속
        self._title = self._hint = ""
        self._then = None
        self._final_t = None                                # 마무리 인사가 흐른 시간(None이면 아직)
        self._timer = QTimer(self)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self._tick)
        self._reset()
        parent.installEventFilter(self)
        self.hide()

    # ---- 바깥에서 부르는 것
    def start(self, title, hint=""):
        self._title, self._hint = title, hint
        self._reset()
        self.setGeometry(self.parent().rect())
        self.raise_()
        self.show()
        self.setFocus()
        self._timer.start()

    def stop(self):
        self._timer.stop()
        self._then = None
        self._final_t = None
        self.hide()

    def finish(self, then):
        """마무리 인사를 시작했으면 True(끝난 뒤 then을 부른다). 대기 화면이 없었거나 아주 잠깐만
        떠 있었으면 False — 부른 쪽이 그대로 이어서 처리하면 된다."""
        if not self._timer.isActive() or self._final_t is not None or self._elapsed() < FINALE_MIN_WAIT:
            return False
        self._then, self._final_t = then, 0.0
        self.update()
        return True

    # ---- 시간
    def _reset(self):
        self._then = None
        self._final_t = None
        self._t0 = self._last = time.perf_counter()
        self._index = -1
        self._tunes = []
        self._next_scene()
        status, tips = list(STATUS_KEYS), list(TIP_KEYS)
        random.shuffle(status)
        random.shuffle(tips)
        self._messages = [k for i in range(len(tips)) for k in (status[i % len(status)], tips[i])]

    def _elapsed(self):
        return (time.perf_counter() - self._t0) * self._speed

    def _next_scene(self):
        self._index += 1
        i = self._index
        self._scene = OPENING[i] if i < len(OPENING) else LOOP[(i - len(OPENING)) % len(LOOP)]
        self._scene_t = 0.0
        if self._scene != SCENE_MARCH:                      # 가락은 한 바퀴 다 돌 때까지 겹치지 않게
            if not self._tunes:
                prev = getattr(self, "_tune", None)
                self._tunes = random.sample(list(MELODIES), len(MELODIES))
                if self._tunes[-1] == prev:
                    self._tunes.reverse()
            self._tune = self._tunes.pop()
            n = len(MELODIES[self._tune])
            self._order = random.sample(range(n), n)

    def _tick(self):
        now = time.perf_counter()
        dt = min(.1, now - self._last) * self._speed        # 잠깐 멈췄어도 장면이 건너뛰지 않게
        self._last = now
        if self._final_t is not None:
            self._final_t += dt
            if self._final_t >= FINALE_SEC:
                then = self._then
                self.stop()
                if then:
                    then()
                return
        else:
            self._scene_t += dt
            if self._scene_t >= DURATION[self._scene]:
                self._next_scene()
        self.update(self._card().toAlignedRect())           # 카드만 다시 그린다

    # ---- 입력 막기
    def eventFilter(self, obj, ev):
        if obj is self.parent() and ev.type() == QEvent.Type.Resize and self.isVisible():
            self.setGeometry(self.parent().rect())
        return False

    def mousePressEvent(self, e): e.accept()
    def mouseReleaseEvent(self, e): e.accept()
    def mouseDoubleClickEvent(self, e): e.accept()
    def wheelEvent(self, e): e.accept()
    def keyPressEvent(self, e): e.accept()

    # ---- 그리기
    def _card(self):
        return QRectF((self.width() - self.CARD_W) / 2, (self.height() - self.CARD_H) / 2,
                      self.CARD_W, self.CARD_H)

    def _message(self):
        if self._final_t is not None:
            return _text("finale_hint")
        t = self._elapsed()
        if self._hint and t < HINT_FIRST_SEC:
            return self._hint
        t -= HINT_FIRST_SEC if self._hint else 0
        return _text(self._messages[int(t / MESSAGE_SEC) % len(self._messages)])

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(event.rect(), C_DIM)
        card = self._card()
        p.setPen(Qt.NoPen)
        p.setBrush(C_CARD)
        p.drawRoundedRect(card, 16, 16)

        k = (self.CARD_W - 2 * self.PAD) / SCENE_W
        box = QRectF(card.left() + self.PAD, card.top() + self.PAD, SCENE_W * k, SCENE_H * k)
        p.setBrush(C_SCENE)
        p.drawRoundedRect(box, 12, 12)
        p.save()
        p.setClipRect(box)
        p.translate(box.topLeft())
        p.scale(k, k)
        if self._final_t is not None:
            _scene_finale(p, self._final_t)
        else:
            t, dur = self._scene_t, DURATION[self._scene]
            p.setOpacity(_clamp(t / .4) * _clamp((dur - t) / .5))
            SCENES[self._scene](p, t, dur, MELODIES[self._tune], self._order)
            if self._scene == SCENE_CHOIR and t > dur * .62:     # 다 자라면 어떤 가락인지 알려 준다
                self._label(p, QRectF(0, 5, SCENE_W - 10, 16), Qt.AlignRight | Qt.AlignVCenter,
                            _text("melody." + self._tune), 11, False, C_HEAD)
        p.restore()

        if self._final_t is not None:
            title = _text("finale_title")
        else:
            title = _text("elapsed", title=self._title, sec=int(self._elapsed()))
        y = box.bottom() + 14
        self._label(p, QRectF(card.left(), y, self.CARD_W, 26), Qt.AlignCenter, title, 16, True, C_TITLE)
        self._label(p, QRectF(card.left() + 18, y + 32, self.CARD_W - 36, 44),
                    Qt.AlignHCenter | Qt.TextWordWrap, self._message(), 12, False, C_HINT)
        p.end()

    @staticmethod
    def _label(p, rect, flags, text, px, bold, color):
        f = QFont()
        f.setPixelSize(px)
        f.setBold(bold)
        p.setFont(f)
        p.setPen(color)
        p.drawText(rect, int(flags), text)


# ------------------------------------------------------------------ 미리 보기
if __name__ == "__main__":
    import sys
    from PySide6.QtWidgets import QApplication

    speed = float(sys.argv[sys.argv.index("--fast") + 1]) if "--fast" in sys.argv else 1.0
    app = QApplication(sys.argv)
    win = QWidget()
    win.setWindowTitle("Sprouty loading preview")
    win.resize(900, 600)
    overlay = BusyOverlay(win, speed)
    win.show()
    overlay.start("악보를 인식하고 있습니다",
                  "처음 여는 악보는 시간이 걸립니다.\n한 번 인식한 악보는 다음부터 바로 열립니다.")
    # 3분 뒤 마무리 인사를 하고 닫는다
    QTimer.singleShot(int(180_000 / speed), lambda: overlay.finish(win.close) or win.close())
    sys.exit(app.exec())
