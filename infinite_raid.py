"""Бесконечный рейд «The Honored One» (открыт 15 минут раз в час) и возврат в рейд Махито.

Запускается после покупки в Global Shop (персонаж стоит у магазина, меню магазина открыто):
    крестик магазина → M → карту тащим сверху вниз (до кнопки Quests) → значок «The Honored One»
    → Teleport → персонаж летит и приземляется → F → строка «The Honored One» → Create
    → рядом появляется голубой круг: идём в него и стоим ~10 с («Starting in N seconds»)
    → рейд начался: респавн → 3 → R (аура) → техника обратно → спам способностей,
      --inf-fight-sec секунд (≈3.7 млрд/с → 500 млрд за ~2.5 мин)
    → Return слева (телепорт на старт).
Возврат в Махито:
    N → Return Menu → Confirm → главное меню: Gamemodes → Raids → вкладка Create → Mahito
    → Normal → Modifiers (Weaker + Hardcore) → Create ×2 → лобби: Start → дальше обычный цикл (Ready).

Шаблоны: templates/inf_*.png (окно шириной 1920) + часть шаблонов магазина (shop_*.png).
Модификаторы — переключатели: включён ли, видно по красному слову в строке «Normal, Lv. 5000+, Weaken, Hardcore»,
поэтому повторный клик их не выключит.
"""

import math
import re
import time
from datetime import datetime

import cv2
import numpy as np
import pydirectinput

import digits
import vision
import global_shop
from global_shop import RobloxError, StepFailed


class AlreadyDone(StepFailed):
    """Игра не даёт создать рейд: «1 Infinite Raid per interval» — в этот час уже был."""

# шаблон: область поиска (x0, y0, x1, y1) в пикселях окна шириной 1920 (None — весь экран)
ROI = {
    "map_label": None,                      # подпись «The Honored One» на карте
    "teleport": (1450, 780, 1920, 940),     # Teleport в карточке на карте
    "entry": (0, 180, 700, 420),            # строка «The Honored One» в меню Infinite Raids
    "create": (1350, 930, 1920, 1080),      # ✓ Create внизу справа
    "prompt": (900, 450, 1600, 750),        # подсказка «F The Honored One»
    "starting": (500, 250, 1500, 550),      # «Starting in N seconds» — стоим в круге
    "panel": (0, 330, 450, 460),            # «Infinite Raid (Rank N)» — рейд идёт
    "return_menu": (300, 600, 1600, 950),   # Return Menu в меню N
    "return_menu2": (300, 600, 1600, 950),  # то же (вырезан из скрина другого масштаба)
    "gamemodes": (0, 480, 900, 620),        # Gamemodes в главном меню
    "gm_raids": (400, 400, 1500, 650),      # Raids в окне Gamemodes
    "create_tab": (700, 0, 1400, 100),      # вкладка Create в меню Raids
    "mahito": (0, 150, 700, 1080),          # строка Mahito в списке
    "lobby_start": (600, 940, 1350, 1080),  # Start внизу в лобби рейда
    "return_top": (650, 110, 1270, 250),    # Return сверху по центру в конце рейда («Teleporting to the lobby in N»)
    "normal": (880, 610, 1920, 690),        # сложность Normal (не выбрана)
    "normal_on": (880, 610, 1920, 690),     # сложность Normal (выбрана — белая)
    "modifiers": (450, 970, 950, 1040),     # кнопка Modifiers
    "modifiers2": (450, 970, 950, 1040),    # она же, когда за ней другой фон
    "weaker": (550, 880, 1250, 1080),       # Weaken в окошке модификаторов
    "hardcore": (550, 880, 1250, 1080),     # Hardcore там же
    "hdr_weaken": (740, 230, 1850, 290),    # красное «Weaken» в строке над описанием — включён
    "hdr_hardcore": (740, 230, 1850, 290),  # красное «Hardcore» — включён
}
# шаблоны, для которых пока нет скриншотов: если файла нет — шаг падает с просьбой прислать скрин
OPTIONAL = {
    "confirm": (550, 520, 1370, 720),       # Confirm в окне «go back to the Main Menu?» (в мире)
    "cannot": (600, 380, 1320, 470),         # окно «Cannot Create» (уже был в бесконечном рейде в этот час)
    "okay": (700, 560, 1220, 690),           # ✓ Okay в этом окне
    "players": (0, 150, 1920, 900),
    "waiting": (0, 100, 1920, 860),          # «Waiting for Players...» над кругом (ищется в нескольких масштабах)          # «N/5 Players» под отсчётом (ищется в нескольких масштабах)
}
THRESHOLD = 0.8
DMG_ROI = (164, 421, 300, 439)              # число после «Current Damage:»
TOKENS_ROI = (1550, 440, 1920, 660)         # список наград справа; «Obtained N Infinity Tokens» — первая строка
STATS_PATH = global_shop.BASE / "inf_stats.json"


def load_templates():
    tpl = {}
    for name in list(ROI) + list(OPTIONAL):
        path = vision.TEMPLATES / f"inf_{name}.png"
        if name in OPTIONAL and not path.exists():
            continue
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        if img is not None:
            tpl[name] = img
        # варианты шаблона: inf_<name>_2.png, _3… (та же надпись на другом фоне) — берётся лучший
        extra = [cv2.imread(str(q), cv2.IMREAD_GRAYSCALE)
                 for q in sorted(vision.TEMPLATES.glob(f"inf_{name}_[0-9]*.png"))]
        if extra and name in tpl:
            tpl[name] = [tpl[name]] + [e for e in extra if e is not None]
    return tpl


def find(gray, tpl, name, threshold=THRESHOLD):
    """Центр шаблона (x, y, score) в координатах окна шириной 1920 или None."""
    if name not in tpl:
        return None
    x0, y0, x1, y1 = ROI.get(name) or OPTIONAL.get(name) or (0, 0, gray.shape[1], gray.shape[0])
    roi = gray[y0:y1, x0:x1]
    best = None
    for t in (tpl[name] if isinstance(tpl[name], list) else [tpl[name]]):
        if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
            continue
        _, s, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED))
        if s >= threshold and (best is None or s > best[2]):
            best = (x0 + mx + t.shape[1] / 2, y0 + my + t.shape[0] / 2, s)
    return best


TEXT_SCALES = (0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 1.8, 2.2)


def starting_text(gray, tpl):
    """Надпись «Starting in N seconds / N/5 Players» (стоим в круге, идёт отсчёт).

    Надпись пульсирует: бывает вдвое крупнее шаблона и уезжает за край, поэтому ищем
    «Starting in» и «Players» в нескольких масштабах по уменьшенному вдвое снимку."""
    if find(gray, tpl, "starting", 0.7):
        return True
    small = cv2.resize(gray[150:900], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for name in ("starting", "players"):
        ts = tpl.get(name)
        if ts is None:
            continue
        for t in (ts if isinstance(ts, list) else [ts]):   # _2 — полупрозрачная надпись над водой
            for sc in TEXT_SCALES:
                tt = cv2.resize(t, None, fx=sc / 2, fy=sc / 2, interpolation=cv2.INTER_AREA)
                if tt.shape[0] > small.shape[0] or tt.shape[1] > small.shape[1]:
                    continue
                if cv2.minMaxLoc(cv2.matchTemplate(small, tt, cv2.TM_CCOEFF_NORMED))[1] >= 0.7:
                    return True
    return False


def countdown_color(img):
    """Огромная надпись отсчёта (бледно-голубые буквы с синей обводкой, бывает на пол-экрана и
    уезжает вниз за полоски HP): много пикселей её цвета. Вода насыщенно-синяя, стены тёмные."""
    im = img[150:860].astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    m = ((r >= 95) & (r <= 145) & (g >= 140) & (g <= 185) & (b >= 170) & (b <= 215)
         & (g - r >= 25) & (g - r <= 60) & (b - g >= 12) & (b - g <= 45))
    return int(m.sum()) >= 40000


def waiting_label(gray, tpl):
    """Надпись «Waiting for Players...» над кругом ожидания: (x, y) или None."""
    ts = tpl.get("waiting")
    if ts is None:
        return None
    x0, y0, x1, y1 = OPTIONAL["waiting"]
    roi = gray[y0:y1, x0:x1]
    best = None
    for t in (ts if isinstance(ts, list) else [ts]):    # _2 — полупрозрачная надпись над водой
        for sc in (0.6, 0.8, 1.0, 1.25, 1.5):
            tt = cv2.resize(t, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            if tt.shape[0] > roi.shape[0] or tt.shape[1] > roi.shape[1]:
                continue
            _, v, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(roi, tt, cv2.TM_CCOEFF_NORMED))
            if best is None or v > best[2]:
                best = (x0 + mx + tt.shape[1] / 2, y0 + my + tt.shape[0] / 2, v)
    return best if best and best[2] >= 0.75 else None


def find_circle(img, around=False):
    """Голубой круг ожидания игроков: (x, y, площадь) самого большого ярко-голубого пятна или None.

    Вода вокруг тоже синяя, но темнее и без зелёного: круг ~ (10, 185, 235), вода ~ (5, 100, 180)."""
    im = img.astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    m = ((g > 170) & (b > 215) & (r < 140) & (g - r > 90)).astype(np.uint8)
    m[:400, :] = 0             # круг лежит на земле; выше горизонта — голубые вихри кристалла
    m[820:, :] = 0             # полоски HP / слоты
    # (кнопок способностей справа в мире нет — правый край не вырезаем, круг бывает и там)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if around:
        # стоим внутри: кольцо видно и слева, и справа от персонажа и доходит до низа кадра
        ys, xs = np.nonzero(m)
        return bool(len(xs) > 3000 and xs.min() < 800 and xs.max() > 1120 and ys.max() >= 780)
    near = _blobs(m)
    if not any(a > 3000 and cy > 520 and 500 < cx < 1420 for cx, cy, a, *_ in near):
        # дальний круг — плоская горизонтальная полоска, ширина растёт к низу кадра (перспектива);
        # голубые всполохи кристалла крупнее, но наклонные. Ник и HP режут круг на куски — склеиваем по ширине
        far = [(a, cx, cy) for cx, cy, a, w, h, ang in _blobs(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 31), np.uint8)))
               if cy < 470 and abs(ang) <= 8 and w >= 3.5 * h and a >= 0.45 * w * h
               and 0.65 < w / (2.6 * (cy - 370)) < 1.5]
        if far:
            a, cx, cy = max(far)
            return cx, cy, a
    # вдали на круг не похоже (наклонное, узкое, рваное) — всполох
    ok = [(a, cx, cy) for cx, cy, a, w, h, ang in near
          if cy >= 470 or (abs(ang) <= 10 and w >= 2 * h and a >= 0.3 * w * h)]
    if not ok:
        return None
    a, cx, cy = max(ok)
    return cx, cy, a


def _blobs(m, min_area=400):
    """Пятна маски: (x, y центра, площадь, ширина, высота, наклон в градусах)."""
    out = []
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    for k in range(1, n):
        x, y, w, h, a = (int(v) for v in st[k])
        if a < min_area:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == k)
        vec = np.linalg.eigh(np.cov(xs, ys))[1]
        ang = (np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) + 90) % 180 - 90
        out.append((float(cen[k][0]), float(cen[k][1]), a, w, h, ang))
    return out


POS_ROI = (60, 266, 180, 284)                # «-815, -13, 305» под миникартой
CIRCLE_POS = (-815, 308)                     # где круг появлялся раньше (x, z) — но не всегда
WALK_TO_CIRCLE = False                       # поход по координатам выключен: круг появляется в разных местах


def read_pos(img):
    """Координаты персонажа (x, z) из подписи под миникартой или None.

    OCR теряет минусы и запятые: «-815, -13, 305» читается как «81513305»."""
    x0, y0, x1, y1 = POS_ROI
    t = digits.read_text(img[y0:y1, x0:x1], 0.4)
    m = re.search(r"(\d{3})1[3?](\d{3})", t)
    if not m:
        return None
    return -int(m.group(1)), int(m.group(2))


def read_damage(img):
    """Текст «Current Damage» для лога (свой OCR путает запятые и иногда теряет цифру,
    поэтому бой идёт по времени, а это число — только для сведения)."""
    x0, y0, x1, y1 = DMG_ROI
    return digits.read_text(img[y0:y1, x0:x1]).replace("?", ",")


def read_inf_tokens(img):
    """Сколько Infinity Tokens дали за рейд: первая строка наград справа «Obtained 1,100 Infinity Tokens»
    (число и слово красные; строки ниже перекрыты кнопками способностей). None — не прочитал."""
    a = img.astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    x0, y0, x1, y1 = TOKENS_ROI
    red = ((r > 170) & (g < 110) & (b < 120) & (r - g > 90))[y0:y1, x0:x1].astype(np.uint8)
    rows = np.nonzero(red.sum(axis=1) > 2)[0]
    if not rows.size:
        return None
    top = end = rows[0]                      # верхняя красная строка
    for y in rows[1:]:
        if y - end > 3:
            break
        end = y
    band = red[top:end + 1]
    boxes = digits.segment(band)
    if not boxes:
        return None
    h = band.shape[0]
    out, prev = [], None
    for bx0, bx1, by0, by1 in boxes:             # цифры до слова «Infinity» (пробел не шире запятой)
        if prev is not None and bx0 - prev > 0.6 * h:
            break
        if bx1 - bx0 < 0.25 * h:                 # тонкая «I» из «Infinity» — число кончилось
            break
        ch, score = digits.classify(band[by0:by1, bx0:bx1])
        if score < 0.5 or not ch.isdigit():
            break
        out.append(ch)
        prev = bx1
    return int("".join(out)) if out else None


def load_stats():
    import json
    try:
        return json.loads(STATS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"runs": 0, "tokens": 0}


def save_stats(st):
    import json
    STATS_PATH.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


class InfiniteRaid:
    """m — макрос рейда (клики, снимки, лог, уведомления, hold/release), shop — GlobalShop."""

    def __init__(self, m, shop):
        self.m = m
        self.a = m.a
        self.shop = shop
        self.tpl = load_templates()
        self.state = "-"
        self.last = None         # итог последнего захода (для /status)
        self.skipped = False     # последний шаг пропущен (рейд в этом часу уже был)
        self.rbx_error = False   # последний шаг упал на окне ошибки Roblox — дальше только перезаход
        self.done_hour = None    # час ("%Y-%m-%d %H"), в котором бой уже был — после перезахода не повторять

    # ---- снимки и клики

    def snap(self):
        img = vision.normalize(self.m.grab(self.m.hwnd))
        return img, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    def click_at(self, x, y, gray):
        self.m.click(self.m.hwnd, x / gray.shape[1], y / gray.shape[0])

    def wait_for(self, name, timeout, every=0.4, shop_tpl=False, threshold=THRESHOLD):
        end = time.time() + timeout
        while time.time() < end:
            self.shop.check_running()
            img, gray = self.snap()
            hit = (global_shop.find(gray, self.shop.tpl, name, threshold) if shop_tpl
                   else find(gray, self.tpl, name, threshold))
            if hit:
                return hit, img, gray
            time.sleep(every)
        raise StepFailed(f"не дождался «{name}» за {timeout:.0f} с")

    def click_wait(self, name, timeout, pause=0.6, **kw):
        (x, y, _), _, gray = self.wait_for(name, timeout, **kw)
        time.sleep(0.3)
        self.click_at(x, y, gray)
        time.sleep(pause)

    def need(self, name, what):
        if name not in self.tpl:
            raise StepFailed(f"нет шаблона inf_{name}.png — пришли скрин экрана «{what}»")

    MAHITO_SCREENS = ("normal", "modifiers", "weaker", "hardcore")

    def ready(self):
        """Есть шаблоны для возврата в Махито (без них уходить из мира нельзя — застрянем в меню)."""
        return all(n in self.tpl for n in self.MAHITO_SCREENS)

    # ---- шаги

    def run(self):
        """Бесконечный рейд (если открыт), потом обратно в Махито. True — стоим в лобби Махито."""
        if datetime.now().minute >= 50:      # рейд открывается в :00 — пришли раньше, ждём
            self.m.log("бесконечный рейд: жду открытия в :00")
            while datetime.now().minute >= 50:
                self.shop.check_running()
                time.sleep(1)
        start_hour = datetime.now().hour
        if not self.step("закрыть магазин", self.close_shop):
            return self.back_to_mahito()
        enter = [("телепорт к The Honored One", self.teleport), ("создать рейд", self.create),
                 ("круг ожидания", self.circle)]
        attempt = 0
        first = 0                      # с какого шага входить (повтор у кристалла — без телепорта)
        _, gray = self.snap()
        if find(gray, self.tpl, "panel"):   # уже внутри рейда (зашли вручную) — сразу бой
            self.m.log("бесконечный рейд: уже идёт — сразу в бой")
            first = len(enter)
        while True:
            attempt += 1
            failed = next((name for name, fn in enter[first:] if not self.step(name, fn)), None)
            if failed is None:
                if self.step("бой", self.fight):
                    self.done_hour = datetime.now().strftime("%Y-%m-%d %H")
                    self.step("выход из рейда", self.leave)
                break
            if self.rbx_error or self.error_on_screen():
                return False                 # выкинуло из игры — вызывающий перезайдёт
            n = datetime.now()
            # рейд открыт 15 минут: не попали — пробуем снова до :inf_retry_until (если не «уже был в этом часу»)
            if self.skipped or n.hour != start_hour or n.minute >= self.a.inf_retry_until:
                break
            self.m.release()
            time.sleep(1.5)
            if self.wait_panel(6):     # шаг «не удался», а рейд на самом деле начался — сразу в бой
                self.m.log(f"бесконечный рейд: шаг «{failed}» не удался, но персонаж уже в рейде — в бой")
                first = len(enter)
                continue
            _, gray = self.snap()
            first = 1 if find(gray, self.tpl, "prompt") else 0
            self.m.log(f"бесконечный рейд: попытка {attempt} не удалась ({failed}) — пробую ещё раз "
                       f"{'у кристалла' if first else 'с телепорта'} (до :{self.a.inf_retry_until:02d})")
        return self.back_to_mahito()

    def back_to_mahito(self):
        """N → Return Menu → Gamemodes → Raids → Create → Mahito (Normal, Weaken, Hardcore) → Start.
        True — стоим в лобби Махито."""
        back = [("главное меню", self.to_menu), ("меню рейдов", self.open_raids),
                ("создать рейд Махито", self.create_mahito), ("лобби Махито", self.lobby_start)]
        if self.error_on_screen():
            self.m.log("возврат в Махито: на экране окно ошибки Roblox")
            self.state = "ошибка: окно ошибки Roblox"
            return False
        for name, fn in back:
            if not self.step(name, fn, prefix="возврат в Махито"):
                self.state = f"ошибка: {name}"
                return False
        self.state = "рейд Махито"
        return True

    def wait_panel(self, sec):
        """Ждать до sec секунд панель «Infinite Raid» (рейд идёт). True — появилась."""
        end = time.time() + sec
        while True:
            try:
                _, gray = self.snap()
                if find(gray, self.tpl, "panel"):
                    return True
            except Exception:
                pass
            if time.time() >= end:
                return False
            time.sleep(1)

    def error_on_screen(self):
        try:
            img, _ = self.snap()
        except Exception:
            return False
        return global_shop.roblox_error(img)

    def step(self, name, fn, prefix="бесконечный рейд"):
        self.skipped = False
        self.rbx_error = False
        self.state = f"{prefix}: {name}"
        self.shop.state = self.state
        self.m.log(f"{prefix}: {name}")
        try:
            fn()
            return True
        except AlreadyDone as e:
            self.m.release()
            self.m.log(f"{prefix}: {e} — пропускаю")
            self.last = f"{time.strftime('%H:%M')} пропущен: {e}"
            self.skipped = True
            return False
        except StepFailed as e:
            self.m.release()
            self.rbx_error = isinstance(e, RobloxError)
            self.shop.fail(f"{prefix}: {name}", e)
            self.last = f"{time.strftime('%H:%M')} ошибка на шаге «{name}»: {e}"
            return False

    def close_shop(self):
        for _ in range(3):
            _, gray = self.snap()
            if not global_shop.find(gray, self.shop.tpl, "shop_header"):
                return
            self.shop.close_menu()
            time.sleep(1)
        _, gray = self.snap()
        if not global_shop.find(gray, self.shop.tpl, "shop_header"):
            return                      # закрылся с последнего раза — Esc открыл бы меню Roblox
        pydirectinput.press("esc")      # не закрылось крестиком
        time.sleep(1)

    def drag_map(self, part=1.0):
        """Карту — сверху вниз почти на весь экран (как рукой: от верха до кнопки Quests).
        part < 0 — обратно вверх на эту долю."""
        x0, y0, w, h = vision_rect(self.m)
        top, bottom = y0 + int(h * 0.08), y0 + int(h * 0.86)
        sx = x0 + w // 2
        if part > 0:
            sy, ey = top, top + int((bottom - top) * part)
        else:
            sy, ey = bottom, bottom - int((bottom - top) * -part)
        pydirectinput.moveTo(sx, sy)
        time.sleep(0.1)
        pydirectinput.mouseDown()
        time.sleep(0.1)
        steps = 15
        for i in range(1, steps + 1):
            pydirectinput.moveTo(sx, sy + (ey - sy) * i // steps)
            time.sleep(0.02)
        time.sleep(0.1)
        pydirectinput.mouseUp()
        time.sleep(0.6)

    def teleport(self):
        if not self.shop.open_map():
            raise StepFailed("карта не открылась (M)")
        time.sleep(0.8)
        hit = None
        # карта открывается вокруг персонажа; рейд севернее магазина — тащим вниз целыми рывками
        # (короткие рывки карта почти не принимает; рывок ~840 px меньше высоты экрана — подпись не проскочит),
        # до 3 рывков; не нашли — обратно вверх
        for drag in (None,) + (1.0,) * 3 + (-1.0,) * 5:
            if drag:
                self.drag_map(drag)
            _, gray = self.snap()
            hit = global_shop.find_map(gray, [self.tpl["map_label"]])
            if hit:
                break
        if hit is None:
            p = self.shop.save_snap("inf_map")
            raise StepFailed(f"на карте не нашёл «The Honored One» (снимок {p.name})")
        x, y, score, sc = hit
        self.m.log(f"бесконечный рейд: «The Honored One» на карте ({x:.0f},{y:.0f}) совпадение {score:.2f}")
        for cx, cy in ((x, y - 50 * sc), (x, y)):   # значок над подписью, потом сама подпись
            self.click_at(cx, cy, gray)
            time.sleep(0.8)
            self.shop.save_snap("inf_tp")      # что выбрано перед Teleport (для разбора промахов)
            try:
                self.click_wait("teleport", 3, pause=0.5)
                break
            except StepFailed:
                continue
        else:
            raise StepFailed("не появилась кнопка Teleport")
        # полёт и приземление; карта может остаться открытой
        time.sleep(3)
        _, gray = self.snap()
        ret = global_shop.find(gray, self.shop.tpl, "map_return")
        if ret:
            self.click_at(ret[0], ret[1], gray)
            time.sleep(1)
        self.shop.level_camera()         # заваленная камера: не видно ни круга, ни кнопок
        try:
            self.wait_for("prompt", 8)
        except StepFailed:
            self.search_prompt()

    def search_prompt(self):
        """Подсказки F после телепорта нет — походить вокруг: шаг вперёд, поворот камеры,
        шаги всё длиннее (раскручивающаяся спираль). Подсказка появилась — стоим."""
        p = self.shop.save_snap("inf_landing")
        self.m.log(f"бесконечный рейд: подсказки F нет — ищу вокруг (снимок {p.name})")
        end = time.time() + 60
        step = 0.6
        try:
            while time.time() < end:
                self.shop.check_running()
                self.m.hold({"w"})
                stop = time.time() + step
                while time.time() < stop:
                    _, gray = self.snap()
                    if find(gray, self.tpl, "prompt"):
                        self.m.release()
                        time.sleep(0.3)
                        _, gray = self.snap()
                        if not find(gray, self.tpl, "prompt"):   # проскочили по инерции — чуть назад
                            self.m.hold({"s"})
                            time.sleep(0.3)
                            self.m.release()
                            time.sleep(0.3)
                            _, gray = self.snap()
                        if find(gray, self.tpl, "prompt"):
                            self.m.log("бесконечный рейд: подсказка F найдена")
                            return
                        self.m.hold({"w"})
                    time.sleep(0.05)
                self.m.release()
                self.look_around()          # поворот камеры — следующий шаг в другую сторону
                step = min(step + 0.25, 2.5)
        finally:
            self.m.release()
        p = self.shop.save_snap("inf_search")
        raise StepFailed(f"подсказка F рядом с телепортом не нашлась (снимок {p.name})")

    def create(self):
        for _ in range(3):
            pydirectinput.press("f")
            try:
                self.click_wait("entry", 4, pause=0.8)
                break
            except StepFailed:
                _, gray = self.snap()
                if not find(gray, self.tpl, "prompt"):
                    # персонажа отнесло от подсказки (вода) — найти её снова
                    try:
                        self.search_prompt()
                    except StepFailed:
                        pass
                continue
        else:
            raise StepFailed("меню Infinite Raids не открылось или рейд «The Honored One» закрыт")
        self.click_wait("create", 4, pause=1.0)
        end = time.time() + 2.5
        while time.time() < end:
            _, gray = self.snap()
            if find(gray, self.tpl, "cannot"):
                ok = find(gray, self.tpl, "okay")
                if ok:
                    self.click_at(ok[0], ok[1], gray)
                    time.sleep(0.8)
                _, gray = self.snap()
                if global_shop.find(gray, self.shop.tpl, "raids_close"):
                    try:
                        self.shop.close_raids_menu(3)
                    except StepFailed:
                        pass
                raise AlreadyDone("в этом интервале бесконечный рейд уже был (Cannot Create)")
            time.sleep(0.3)

    def look_around(self):
        """Повернуть камеру (правая кнопка + сдвиг мыши)."""
        x0, y0, w, h = vision_rect(self.m)
        pydirectinput.moveTo(x0 + w // 2, y0 + h // 2)
        pydirectinput.mouseDown(button="right")
        time.sleep(0.05)
        for _ in range(5):
            pydirectinput.moveRel(60, 0, relative=True)
            time.sleep(0.02)
        pydirectinput.mouseUp(button="right")
        time.sleep(0.3)

    def pos(self, tries=4):
        """Свои координаты (x, z): несколько кадров, пока не прочитается."""
        for _ in range(tries):
            img, _ = self.snap()
            p = read_pos(img)
            if p:
                return p
            time.sleep(0.15)
        return None

    def walk_to(self, target, tol=3.0, limit=25.0):
        """Дойти до точки (x, z) по координатам под миникартой.

        Направление камеры узнаём по смещению после короткого шага W, потом поворачиваем камеру
        на угол до цели (знак поворота подбирается сам: стало хуже — меняем). True — дошли."""
        end = time.time() + limit
        sign = 1.0                     # +dx мыши поворачивает курс в сторону роста угла atan2(z, x), ~0.5°/px
        prev_err = None
        p = self.pos()
        if p is None:
            return False
        while time.time() < end:
            self.shop.check_running()
            dx, dz = target[0] - p[0], target[1] - p[1]
            dist = math.hypot(dx, dz)
            if dist <= tol:
                self.m.release()
                return True
            step = 0.25 if dist < 10 else 0.5
            self.m.hold({"w"})
            time.sleep(step)
            self.m.release()
            time.sleep(0.15)
            q = self.pos()
            if q is None:
                continue
            hx, hz = q[0] - p[0], q[1] - p[1]
            p = q
            if math.hypot(hx, hz) < 0.8:          # не сдвинулись (стена/камень) — шаг вбок
                self.m.hold({"d"})
                time.sleep(0.4)
                self.m.release()
                p = self.pos() or p
                continue
            dx, dz = target[0] - p[0], target[1] - p[1]
            ang = math.degrees(math.atan2(hx * dz - hz * dx, hx * dx + hz * dz))   # от курса до цели
            prev_err = ang
            turn = int(max(-360, min(360, sign * ang * 2))) if abs(ang) > 12 else 0   # ~2 px на градус
            self.m.log(f"  к кругу: {p} курс ({hx:+.0f},{hz:+.0f}) до цели {dist:.0f}, угол {ang:+.0f}°, поворот {turn}")
            if turn:
                self.shop.turn_camera(turn)
                time.sleep(0.1)
        self.m.release()
        return False

    def circle(self):
        """Дойти до голубого круга и стоять в нём, пока рейд не начнётся.

        Игра: круг без игрока пропадает примерно через 15 с; игроку в круге нужно простоять ~10 с до старта.
        Поэтому: круг не нашли за inf_circle_sec после Create — он уже пропал; простояли в круге inf_stand_sec,
        а рейд не начался — тоже неудача. В обоих случаях run() создаёт рейд заново у кристалла."""
        end = time.time() + self.a.inf_circle_sec
        turns = 0
        inside_since = None            # с какого момента стоим в круге
        last_inside = 0.0
        recreated = 0
        created = time.time()          # когда нажали Create (круг появляется не сразу)
        last_diag = 0.0
        last_seen = time.time()        # когда последний раз видели круг или надпись над ним
        last_turn = 0.0
        last_c = None                  # где последний раз видели круг (доли кадра) и когда
        nudges = 0                     # коротких шагов вперёд после пропажи круга
        parked = False                 # стоим в точке круга (дошли по координатам) — никуда не ходим
        p0 = self.pos()
        if WALK_TO_CIRCLE and p0 and math.hypot(p0[0] - CIRCLE_POS[0], p0[1] - CIRCLE_POS[1]) < 120:
            ok = self.walk_to(CIRCLE_POS)
            self.m.log(f"бесконечный рейд: к кругу по координатам {p0} → {self.pos()} "
                       f"({'дошёл' if ok else 'не дошёл'})")
            # круг бывает и в другом месте — дальше обычный поиск (в точке круга его найдёт проверка «внутри»)
        try:
            while time.time() < end:
                self.shop.check_running()
                img, gray = self.snap()
                if time.time() - last_diag > 10:
                    # диагностика: что видим в круге (раз в 10 с — строка в лог и снимок)
                    last_diag = time.time()
                    c0 = find_circle(img)
                    w0 = waiting_label(gray, self.tpl)
                    p = self.shop.save_snap("circle")
                    self.m.log(f"бесконечный рейд: круг {'нет' if c0 is None else f'({c0[0]:.0f},{c0[1]:.0f})'}, "
                               f"надпись {'нет' if w0 is None else f'({w0[0]:.0f},{w0[1]:.0f})'}, "
                               f"отсчёт {bool(starting_text(gray, self.tpl) or countdown_color(img))}, "
                               f"поворотов {turns} (снимок {p.name})")
                if find(gray, self.tpl, "panel"):
                    return                           # рейд начался
                now = time.time()
                if inside_since and now - inside_since > self.a.inf_stand_sec:
                    # отсчёт бывает не распознан (серые буквы) — рейд мог вот-вот начаться: стоим и ждём панель
                    self.m.release()
                    if self.wait_panel(12):
                        self.m.log("бесконечный рейд: отсчёт не распознал, но рейд начался")
                        return
                    raise StepFailed(f"простоял в круге {self.a.inf_stand_sec:.0f} с — рейд не начался")
                if inside_since and now - last_inside > 3:
                    inside_since = None              # из круга вышли (а не мигнуло распознавание)
                if starting_text(gray, self.tpl) or countdown_color(img):
                    self.m.release()                 # стоим в круге, идёт отсчёт
                    inside_since = inside_since or now
                    last_inside = now
                    end = max(end, now + 5)          # дальше решает правило inf_stand_sec
                    time.sleep(0.3)
                    continue
                if parked:
                    self.m.release()             # в точке круга: ждём отсчёт (не начался за inf_stand_sec — заново)
                    last_inside = now
                    end = max(end, now + 5)
                    time.sleep(0.4)
                    continue
                if find_circle(img, around=True):
                    self.m.release()                 # кольцо вокруг персонажа — стоим, ждём отсчёт
                    inside_since = inside_since or now
                    last_inside = now
                    last_seen = now
                    end = max(end, now + 5)
                    time.sleep(0.4)
                    continue
                c = find_circle(img)
                wl = waiting_label(gray, self.tpl) if c is None else None   # медленно (~0.25 с) — только без круга
                if c is not None or wl is not None:
                    last_seen = time.time()
                if c is not None:
                    last_c = (c[0] / gray.shape[1], c[1] / gray.shape[0], time.time())
                    nudges = 0
                    end = max(end, min(created + 70, time.time() + 12))   # круг виден — дать дойти
                if (c is None and wl is None and last_c and time.time() - last_c[2] < 15
                        and last_c[1] > 0.45 and abs(last_c[0] - 0.5) < 0.2):
                    if last_c[1] < 0.65 and nudges < 3:
                        # круг был чуть впереди (ещё не под ногами) — короткий шаг вперёд
                        nudges += 1
                        self.m.hold({"w"})
                        time.sleep(0.15)
                        self.m.release()
                        time.sleep(0.3)
                        continue
                    # круг был прямо перед ногами и пропал — персонаж его загородил, т.е. стоим в нём:
                    # не крутим камеру, ждём отсчёт (не начнётся за inf_stand_sec — пересоздадим)
                    self.m.release()
                    inside_since = inside_since or now
                    last_inside = now
                    end = max(end, now + 5)
                    time.sleep(0.4)
                    continue
                if c is None and wl is not None:
                    # круга не видно, но над ним висит «Waiting for Players» — идём к надписи
                    x = wl[0] / gray.shape[1]
                    keys = {"w"}
                    if x < 0.44:
                        keys.add("a")
                    elif x > 0.56:
                        keys.add("d")
                    self.m.hold(keys)
                    time.sleep(0.15)
                    continue
                if (c is None and recreated < 2 and time.time() - created > 6 and time.time() - last_seen > 2
                        and find(gray, self.tpl, "prompt")):
                    # круга нет, а подсказка «F The Honored One» на месте — рейд не создался (Create не сработал)
                    recreated += 1
                    self.m.release()
                    self.m.log("бесконечный рейд: круга нет, рядом подсказка F — создаю рейд ещё раз")
                    self.create()
                    created = time.time()
                    end = time.time() + self.a.inf_circle_sec
                    inside_since = None
                    continue
                if c is None and time.time() - last_seen < 1.0:
                    time.sleep(0.1)                  # круг мигнул в распознавании — не крутимся сразу
                    continue
                if c is None:
                    self.m.release()
                    turns += 1
                    if turns % 8 == 0:               # обернулись кругом — пройти вперёд и снова искать
                        self.m.hold({"w"})
                        time.sleep(1.0)
                        self.m.release()
                    self.look_around()
                    continue
                x, y = c[0] / gray.shape[1], c[1] / gray.shape[0]
                if y > 0.65 and abs(x - 0.5) < 0.12:
                    self.m.release()                 # круг под ногами — ждём отсчёт
                    inside_since = inside_since or now
                    last_inside = now
                    end = max(end, now + 5)
                    time.sleep(0.4)
                    continue
                if y > 0.5 and abs(x - 0.5) > 0.08:
                    # круг вплотную сбоку: камера стоит позади персонажа, поэтому поворот + W ведёт мимо —
                    # короткий шаг вбок (и вперёд, если круг ещё впереди ног), камеру не трогаем
                    keys = {"a" if x < 0.5 else "d"}
                    if y < 0.55:
                        keys.add("w")
                    self.m.hold(keys)
                    time.sleep(0.15)
                    self.m.release()
                    time.sleep(0.1)
                    continue
                if abs(x - 0.5) > 0.15 and time.time() - last_turn > 0.8:
                    # круг сбоку — повернуть камеру на него (иначе W+A/D боком часто проходит мимо)
                    self.m.release()
                    # угол по экрану (гориз. FOV Roblox ≈ 102° при 16:9), ~2 px поворота на градус
                    ang = math.degrees(math.atan((2 * x - 1) * math.tan(math.radians(51))))
                    self.shop.turn_camera(int(ang * 2))
                    last_turn = time.time()
                    continue
                keys = {"w"}
                if x < 0.44:
                    keys.add("a")
                elif x > 0.56:
                    keys.add("d")
                self.m.hold(keys)
                if y > 0.42:
                    # круг близко: короткий шаг и стоп — иначе за время распознавания (~0.3 с) пробегаем его насквозь
                    # (пока не вплотную — шаг длиннее: пустой круг живёт ~15 с)
                    time.sleep(0.15 if y > 0.48 else 0.3)
                    self.m.release()
                    time.sleep(0.1)
                else:
                    time.sleep(0.08)
            raise StepFailed(f"круга нет {self.a.inf_circle_sec:.0f} с после Create (пропал или не нашёл)")
        finally:
            self.m.release()

    def fight(self):
        a = self.a
        time.sleep(1)
        for key in ("esc", "r", "enter"):            # респавн
            pydirectinput.press(key)
            time.sleep(0.6)
        time.sleep(a.inf_respawn_wait)
        pydirectinput.press(a.inf_aura_slot)          # 3 → R: аура держит НПС и блокирует урон
        time.sleep(0.6)
        pydirectinput.press(a.inf_aura_key)
        time.sleep(0.8)
        if a.inf_equip:
            pydirectinput.press(a.inf_equip)
            time.sleep(0.4)
        start = time.time()
        dmg, gone_since, last_check, i = None, None, 0.0, 0
        while time.time() - start < a.inf_fight_sec:
            self.shop.check_running()
            now = time.time()
            if now - last_check > 3:
                last_check = now
                img, gray = self.snap()
                if find(gray, self.tpl, "panel"):
                    gone_since = None
                    dmg = read_damage(img) or dmg
                else:
                    gone_since = gone_since or now
                    if now - gone_since > 15:
                        self.m.log("бесконечный рейд: панели рейда не видно 15 с — рейд кончился?")
                        break
                self.state = f"бесконечный рейд: бой {now - start:.0f} с, урон {dmg or '?'}"
            pydirectinput.press(a.inf_keys[i % len(a.inf_keys)])
            i += 1
            time.sleep(a.key_gap)
        self.last = f"{time.strftime('%H:%M')} бой {time.time() - start:.0f} с, урон {dmg or '?'}"
        self.m.log(f"бесконечный рейд: {self.last}")

    def leave(self):
        """Выйти из рейда. В конце игра сама показывает Return сверху по центру и через ~30 с
        телепортирует в лобби; во время боя Return — слева. Жмём то, что есть, и ждём, пока панель рейда пропадёт."""
        end = time.time() + 60
        last_click = 0.0
        shot_at = time.time() + 6       # итоговый экран: ждём Return сверху (конец рейда), но не дольше 6 с
        shot = False
        while time.time() < end:
            self.shop.check_running()
            _, gray = self.snap()
            if not shot and (find(gray, self.tpl, "return_top") or time.time() > shot_at):
                # снимок итогов рейда — в уведомление (награды видно на экране) и в snaps/shop_fail
                shot = True
                time.sleep(1.0)
                img, _ = self.snap()
                p = self.shop.save_snap("inf_result")
                tokens = read_inf_tokens(img)
                st = load_stats()
                st["runs"] += 1
                if tokens:
                    st["tokens"] += tokens
                save_stats(st)
                self.tokens_text = (f"Infinity Tokens +{tokens if tokens is not None else '?'} "
                                    f"(всего {st['tokens']} за {st['runs']} рейдов)")
                self.last = f"{self.last}, {self.tokens_text}"
                self.m.log(f"бесконечный рейд: {self.tokens_text} — снимок {p.name}")
                try:
                    self.m.notify(f"♾️ Бесконечный рейд: {self.last}", with_screen=True)
                except Exception as e:
                    self.m.log(f"бесконечный рейд: уведомление не ушло ({e})")
                continue
            if not find(gray, self.tpl, "panel"):
                if not shot:
                    shot_at = 0               # панель не узнали (другой фон) — сначала снимок итогов
                    continue
                time.sleep(3)                 # телепорт в мир, прогрузка
                return
            if time.time() - last_click > 4:
                hit = (find(gray, self.tpl, "return_top")
                       or global_shop.find(gray, self.shop.tpl, "lobby_return"))
                if hit:
                    self.click_at(hit[0], hit[1], gray)
                    last_click = time.time()
            time.sleep(0.5)
        raise StepFailed("не вышел из рейда за 60 с (Return)")

    # ---- обратно в Махито

    def to_menu(self):
        for _ in range(3):
            # N переключает меню (открыть/закрыть) и открывает его не сразу — жмём, только если меню не видно
            _, gray = self.snap()
            if not (find(gray, self.tpl, "return_menu") or find(gray, self.tpl, "return_menu2")):
                pydirectinput.press("n")
            hit = None
            end = time.time() + 8
            while time.time() < end and not hit:
                time.sleep(0.4)
                _, gray = self.snap()
                hit = find(gray, self.tpl, "return_menu") or find(gray, self.tpl, "return_menu2")
            if hit:
                self.click_at(hit[0], hit[1], gray)
                time.sleep(1.0)
                break
            time.sleep(1)                     # мир ещё грузится; Esc не жмём — откроет меню Roblox
        else:
            raise StepFailed("меню N / Return Menu не появилось")
        end = time.time() + 40
        while time.time() < end:
            self.shop.check_running()
            img, gray = self.snap()
            if global_shop.find(gray, self.shop.tpl, "menu_start") or find(gray, self.tpl, "gamemodes"):
                return
            conf = find(gray, self.tpl, "confirm")
            if conf:
                self.click_at(conf[0], conf[1], gray)
                time.sleep(1.5)
                continue
            time.sleep(0.5)
        raise StepFailed("после Return Menu не появилось главное меню")

    def open_raids(self):
        self.click_wait("gamemodes", 30, pause=1.0)
        self.click_wait("gm_raids", 15, pause=1.5)
        self.click_wait("create_tab", 30, pause=1.0)     # меню рейдов грузится долго (бывает >10 с)

    def create_mahito(self):
        self.click_wait("mahito", 6, pause=1.0)
        # сложность Normal
        for _ in range(4):
            _, gray = self.snap()
            if find(gray, self.tpl, "normal_on"):
                break
            hit = find(gray, self.tpl, "normal")
            if hit:
                self.click_at(hit[0], hit[1], gray)
            time.sleep(0.8)
        else:
            raise StepFailed("не выбралась сложность Normal")
        # модификаторы Weaken и Hardcore (переключатели: жмём, только пока не включён).
        # Кнопка Modifiers тоже переключатель и окошко открывает не сразу — после клика ждём его, а не жмём снова.
        for item, hdr in (("weaker", "hdr_weaken"), ("hardcore", "hdr_hardcore")):
            for _ in range(5):
                _, gray = self.snap()
                if find(gray, self.tpl, hdr):
                    break
                hit = find(gray, self.tpl, item)
                if hit is None:                  # окошко модификаторов закрыто — открыть
                    # кнопка полупрозрачная, шаблон может не совпасть — тогда по её месту
                    btn = (find(gray, self.tpl, "modifiers") or find(gray, self.tpl, "modifiers2")
                           or (710, 1004, 0))
                    self.click_at(btn[0], btn[1], gray)
                    end = time.time() + 3
                    while time.time() < end and hit is None:
                        time.sleep(0.3)
                        _, gray = self.snap()
                        hit = find(gray, self.tpl, item, 0.7)
                    if hit is None:
                        continue
                self.click_at(hit[0], hit[1], gray)
                end = time.time() + 2               # ждём, пока слово появится в строке над описанием
                while time.time() < end:
                    time.sleep(0.3)
                    _, gray = self.snap()
                    if find(gray, self.tpl, hdr):
                        break
            else:
                self.shop.save_snap(f"mod_{item}")
                raise StepFailed(f"не включился модификатор {item}")
        # Create: первый клик может только закрыть окошко модификаторов — жмём, пока не пропадёт
        for _ in range(4):
            _, gray = self.snap()
            if find(gray, self.tpl, "lobby_start"):
                return
            hit = find(gray, self.tpl, "create")
            if hit is None:
                return
            self.click_at(hit[0], hit[1], gray)
            time.sleep(1.5)
        raise StepFailed("Create не сработал")

    def lobby_start(self):
        self.click_wait("lobby_start", 40, pause=2.0)

    def status(self):
        st = load_stats()
        return (f"Бесконечный рейд: {self.last or 'ещё не было'}\n"
                f"Infinity Tokens всего: {st['tokens']} за {st['runs']} рейдов")


def vision_rect(m):
    """Клиентская область окна игры (x, y, w, h) на экране."""
    from winutil import client_rect
    return client_rect(m.hwnd)


def test_mode(files):
    tpl = load_templates()
    for f in files:
        bgr = cv2.imread(f)
        if bgr is None:
            continue
        img = vision.normalize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        parts = [f"{n} ({h[2]:.2f})" for n in tpl if (h := find(gray, tpl, n))]
        c = find_circle(img)
        if c:
            parts.append(f"круг ({c[0]:.0f},{c[1]:.0f}) S={c[2]}")
        if find(gray, tpl, "panel"):
            parts.append(f"урон {read_damage(img)}")
        print(f"{f}: " + (", ".join(parts) or "ничего"))


if __name__ == "__main__":
    import sys
    test_mode(sys.argv[1:])
