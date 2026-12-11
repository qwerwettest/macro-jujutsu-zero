"""Global Shop: в :00 магазин обновляется (общий для всех серверов), надо успеть купить Global Crate.

Дорога из рейда (за --shop-leave-min минут до :00, по часам ПК):
    респавн Esc → R → Enter → Next (итоги «Failure»), Return сверху справа
    → загрузка → меню Raids/Join — красный крестик справа сверху
    → лобби — Return слева → главное меню — Start
    → M (карта) → Global Shop → Track → Return
    → идти к жёлтому маркеру, пока не появится подсказка «F Global Shop» → F (меню магазина).

Покупка: ждём в меню магазина, пока таймер «Restocks In» не дойдёт до нуля (раньше нельзя:
ящики появляются в случайном слоте или не появляются вовсе). После рестока ищем карточки
«Global Crate» с яркой (не серой) надписью, жмём цену → Confirm (несколько раз — игра лагает).
Не больше 3 ящиков за цикл. Потом закрываем меню и стоим у магазина до следующего часа
(раз в пару минут прыжок, чтобы Roblox не выкинул за бездействие).

Шаблоны: templates/shop_*.png (вырезаны из скриншотов окна шириной 1920).
"""

import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pydirectinput

import digits
import vision

BASE = Path(__file__).resolve().parent
STATS_PATH = BASE / "shop_stats.json"
SNAP_DIR = BASE / "snaps" / "shop_fail"

# шаблон: область поиска (x0, y0, x1, y1) в пикселях окна шириной 1920 (None — по всему экрану)
ROI = {
    "return_top": (1150, 0, 1920, 150),     # Return справа сверху (после респавна в рейде)
    "raids_close": (1700, 0, 1920, 100),    # крестик меню Raids / магазина
    "lobby_return": (0, 200, 400, 320),     # Return слева в лобби
    "menu_start": (0, 430, 800, 550),       # Start в главном меню
    "map_label": None,                      # подпись «Global Shop» на карте
    "map_track": (1500, 780, 1920, 920),    # Track в карточке NPC на карте
    "map_return": (700, 980, 1250, 1080),   # Return внизу карты
    "marker": (0, 0, 1920, 1080),           # жёлтый маркер магазина (минимап сверху слева закрываем, HUD_MASK)
    "prompt": (900, 450, 1600, 750),        # подсказка «F  Global Shop»
    "crate_title": (300, 150, 1650, 1000),   # надпись «Global Crate» на карточке
    "confirm": (550, 540, 1050, 660),       # Confirm в окне подтверждения покупки
    "shop_header": (150, 0, 600, 70),       # «Event Shop» — меню магазина открыто
    "rbx_respawn": (0, 950, 500, 1080),     # кнопка Respawn в меню Roblox (Esc)
    "rbx_resume": (1100, 830, 1380, 910),   # «Esc Resume» — открыто меню Roblox, игра клавиш не видит
    "tp_button": (1450, 780, 1920, 940),    # Teleport в карточке точки телепорта на карте
    "buy_failed": (780, 560, 1140, 690),    # Okay в окне «Purchase Failed» (ящики разобрали / сервер не ответил)
}
HUD_MASK = (540, 290)   # минимап и кнопки сверху слева — там те же значки, маркер там не ищем
TP_ICON_DY = 49.5       # значок Jujutsu Tech над подписью (при масштабе шаблона 1.0)
THRESHOLD = 0.8
CRATE_BRIGHT = 200      # надпись доступного ящика белая (255), распроданного — серая (~130)
PRICE_DY = 85           # кнопка цены под надписью карточки
CANCEL_DX = 320         # Cancel правее Confirm в окне покупки
MAX_CRATES = 3          # лимит на игрока за цикл
TIMER_ROI = (1195, 22, 1270, 56)
OWNED_ROI = (775, 24, 855, 54)


MAP_THRESHOLD = 0.68    # подписи на карте ищем в нескольких масштабах (карта помнит зум) — совпадение ниже
MAP_SCALES = np.arange(0.7, 1.42, 0.03)


def find_map(gray, templates, threshold=MAP_THRESHOLD):
    """Подпись на карте при любом зуме: (x, y, score, масштаб) лучшего совпадения или None.

    templates — список шаблонов одной подписи (вырезанных при разном зуме)."""
    best = None
    for t in templates:
        for sc in MAP_SCALES:
            tt = cv2.resize(t, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            _, s, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(gray, tt, cv2.TM_CCOEFF_NORMED))
            if best is None or s > best[2]:
                # масштаб относительно первого шаблона (по ширине) — для сдвига к значку над подписью
                best = (mx + tt.shape[1] / 2, my + tt.shape[0] / 2, s, tt.shape[1] / templates[0].shape[1])
    return best if best and best[2] >= threshold else None


def load_templates():
    tpl = {}
    extra = vision.TEMPLATES / "shop_map_label2.png"     # подпись Global Shop при другом зуме карты
    if extra.exists():
        tpl["map_label2"] = cv2.imread(str(extra), cv2.IMREAD_GRAYSCALE)
    tp = vision.TEMPLATES / "shop_tp_label.png"          # подпись точки телепорта Jujutsu Tech у магазина
    if tp.exists():
        tpl["tp_label"] = cv2.imread(str(tp), cv2.IMREAD_GRAYSCALE)
    for name in ROI:
        path = vision.TEMPLATES / f"shop_{name}.png"
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        tpl[name] = img
        alt = vision.TEMPLATES / f"shop_{name}_alt.png"    # тот же элемент на другом фоне
        if alt.exists():
            tpl[name] = [img, cv2.imread(str(alt), cv2.IMREAD_GRAYSCALE)]
    return tpl


def find(gray, tpl, name, threshold=THRESHOLD, many=False):
    """Центр(ы) шаблона в координатах окна шириной 1920: (x, y, score) / список таких, или None / []."""
    ts = tpl[name] if isinstance(tpl[name], list) else [tpl[name]]
    x0, y0, x1, y1 = ROI[name] or (0, 0, gray.shape[1], gray.shape[0])
    roi = gray[y0:y1, x0:x1]
    if name == "marker":
        roi = roi.copy()
        roi[:max(0, HUD_MASK[1] - y0), :max(0, HUD_MASK[0] - x0)] = 0
    best = None
    for t in ts:                     # несколько вариантов шаблона — берём лучший
        if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
            continue
        r = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
        if best is None or r.max() > best[0].max():
            best = (r, t)
    if best is None:
        return [] if many else None
    res, t = best
    th, tw = t.shape
    out = []
    for _ in range(4 if many else 1):
        _, s, _, (mx, my) = cv2.minMaxLoc(res)
        if s < threshold:
            break
        out.append((x0 + mx + tw / 2, y0 + my + th / 2, s))
        cv2.rectangle(res, (mx - tw, my - th), (mx + tw, my + th), -1, -1)
    return out if many else (out[0] if out else None)


def read_timer(img):
    """Секунды до рестока из «Restocks In: MM:SS» или None."""
    x0, y0, x1, y1 = TIMER_ROI
    m = re.search(r"(\d{1,2})\D(\d{2})$", digits.read_text(img[y0:y1, x0:x1]))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def read_owned(img):
    x0, y0, x1, y1 = OWNED_ROI
    return digits.read_number(img[y0:y1, x0:x1])


def crates(gray, tpl):
    """Карточки Global Crate: список (x, y, доступен ли)."""
    out = []
    for x, y, _ in find(gray, tpl, "crate_title", many=True):
        th, tw = tpl["crate_title"].shape
        r = gray[int(y - th / 2):int(y + th / 2), int(x - tw / 2):int(x + tw / 2)]
        out.append((x, y, float(np.percentile(r, 99)) >= CRATE_BRIGHT))
    return out


class Stats:
    def __init__(self):
        self.d = {"crates": 0, "cycles": 0, "history": []}
        if STATS_PATH.exists():
            try:
                self.d.update(json.loads(STATS_PATH.read_text(encoding="utf-8")))
            except Exception:
                pass

    def add(self, bought, owned):
        self.d["crates"] += bought
        self.d["cycles"] += 1
        self.d["history"] = (self.d["history"] + [{"t": f"{datetime.now():%Y-%m-%d %H:%M}", "bought": bought,
                                                   "tokens": owned}])[-50:]
        STATS_PATH.write_text(json.dumps(self.d, ensure_ascii=False, indent=1), encoding="utf-8")

    def text(self):
        last = self.d["history"][-1] if self.d["history"] else None
        s = f"Global Crate куплено всего: {self.d['crates']} за {self.d['cycles']} обновлений"
        if last:
            s += f"\nПоследнее: {last['t']} — {last['bought']} шт., токенов осталось {last['tokens'] or '?'}"
        return s


class StepFailed(Exception):
    pass


class RobloxError(StepFailed):
    """На экране окно ошибки Roblox — дальше только перезаход в игру."""


ERR_GRAY = (57, 59, 61)      # фон окна ошибки Roblox


def roblox_error(img):
    """Окно ошибки самого Roblox (Disconnected, Teleport Failed, Connection Failed …): серое окно 400×250
    по центру экрана, правая кнопка белая. img — RGB кадр шириной 1920. Рамка у всех таких окон одна, до пикселя."""
    if img is None or img.shape[0] < 700:
        return False
    im = img.astype(np.int16)
    for band in (im[418:428, 770:1150], im[575:595, 770:1150]):   # верх окна и полоса над кнопками
        if np.abs(band.mean((0, 1)) - ERR_GRAY).max() > 8 or band.std() > 6:
            return False
    btn = np.concatenate([im[615:640, 975:1000].reshape(-1, 3), im[615:640, 1110:1130].reshape(-1, 3)])
    return int(btn.min()) > 230


class GlobalShop:
    """Поход в Global Shop и покупка ящиков. m — макрос рейда (клики, снимки, лог, уведомления)."""

    def __init__(self, m):
        self.m = m
        self.a = m.a
        self.tpl = load_templates()
        self.stats = Stats()
        self.state = "рейд"          # что сейчас делает магазинная часть (для /status)
        self.done_hour = None        # час (дата+час), за который уже купили
        self.at_shop = False         # стоим у магазина
        self.just_bought = False     # только что прошёл ресток (дальше — бесконечный рейд)
        self.last_jump = time.time()

    # ---- снимки и клики

    def snap(self):
        hwnd = self.m.hwnd
        img = vision.normalize(self.m.grab(hwnd))
        return img, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    def click_at(self, x, y, gray):
        self.m.click(self.m.hwnd, x / gray.shape[1], y / gray.shape[0])

    def wait_for(self, name, timeout, every=0.4, also=None):
        """Ждать шаблон name до timeout с; also — {имя: действие} для экранов, которые бывают по пути."""
        end = time.time() + timeout
        while time.time() < end:
            self.check_running()
            img, gray = self.snap()
            if roblox_error(img):
                raise RobloxError("на экране окно ошибки Roblox")
            hit = find(gray, self.tpl, name)
            if hit:
                return hit, img, gray
            for other, action in (also or {}).items():
                if action(img, gray):
                    break
            time.sleep(every)
        raise StepFailed(f"не дождался «{name}» за {timeout:.0f} с")

    def check_running(self):
        if not self.m.running.is_set():
            self.m.release()
            self.m.running.wait()

    def save_snap(self, tag):
        """Снимок экрана в snaps/shop_fail/ для разбора (без уведомления)."""
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        p = SNAP_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}.png"
        try:
            img, _ = self.snap()
            cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        except Exception:
            pass
        return p

    def fail(self, step, err):
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        p = SNAP_DIR / f"{datetime.now():%Y%m%d_%H%M%S}.png"
        try:
            img, _ = self.snap()
            cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        except Exception:
            pass
        self.m.release()
        self.m.log(f"магазин: {step} — {err} (снимок {p.relative_to(BASE)})")
        self.m.notify(f"⚠️ Global Shop: {step} — {err}", with_screen=True)

    # ---- когда идти

    def target(self):
        """Ближайший ресток, ради которого идём/ждём: час, который наступит в ближайшие 5 минут."""
        return (datetime.now() + timedelta(minutes=5)).strftime("%Y-%m-%d %H")

    def due(self):
        """Пора уходить из рейда к магазину (за shop_leave_min минут до :00)."""
        now = datetime.now()
        return (self.a.shop and not self.at_shop and now.minute >= self.a.shop_leave_min
                and self.done_hour != self.target())

    # ---- дорога

    def go(self):
        """Из рейда до меню магазина. True — стоим у магазина."""
        steps = [("выход из рейда", self.leave_raid), ("главное меню", self.to_world),
                 ("метка на карте", self.track), ("дорога к магазину", self.walk)]
        in_world = getattr(self.a, "in_world", False) and not getattr(self, "_went", False)
        self._went = True                    # флаг --in-world действует только на первый заход
        for name, fn in steps:
            if in_world and fn == self.leave_raid:
                continue                     # запустили в мире (--in-world) — респавн и выход из рейда не нужны
            if in_world and fn == self.to_world:
                continue                     # уже в мире — главное меню не нужно
            self.state = name
            self.m.log(f"магазин: {name}")
            try:
                fn()
            except StepFailed as e:
                if fn == self.leave_raid and self.still_in_raid():
                    # Return нажался впустую (бывает сразу после Retry: кнопка от прошлого рейда ещё на экране,
                    # а грузится уже новый) — персонаж снова в рейде; выходим ещё раз
                    self.m.log(f"магазин: {e}, а персонаж всё ещё в рейде — выхожу ещё раз")
                    try:
                        fn()
                    except StepFailed as e2:
                        e = e2
                    else:
                        continue
                if fn == self.leave_raid and not self.still_in_raid():
                    # после респавна нет Return — скорее всего, стоим не в рейде, а в мире (перезашли в игру):
                    # пробуем сразу карту; не выйдет — track() сам сообщит об ошибке
                    self.m.log(f"магазин: {e} — похоже, персонаж в мире, иду сразу к карте")
                    self.close_rbx_menu()
                    in_world = True
                    continue
                self.fail(name, e)
                self.state = f"ошибка: {name}"
                return False
        self.at_shop = True
        self.state = "у магазина"
        return True

    def leave_raid(self):
        self.m.release()
        # (N → Return Menu в рейде не работает — только респавн)
        from raid_base import find_button   # Next на итогах «Failure»

        def click_next(img, gray):
            b = find_button(img, self.m.tpl, self.a.threshold)
            if b and b[0] in ("next", "close"):
                self.m.click(self.m.hwnd, b[1], b[2])
                time.sleep(1)
                return True
            return False

        hit = None
        for attempt in range(3):
            self.respawn()
            time.sleep(2)
            try:
                hit, _, gray = self.wait_for("return_top", 15, also={"next": click_next})
                break
            except StepFailed:
                self.save_snap("respawn")
                self.m.log(f"магазин: после респавна нет Return (попытка {attempt + 1}) — ещё раз")
                self.close_rbx_menu()
        if hit is None:
            raise StepFailed("после респавна не появилась кнопка Return")
        x, y, _ = hit
        # сразу после появления клик по Return может не пройти — жмём, пока кнопка не пропадёт
        for _ in range(10):
            self.click_at(x, y, gray)
            time.sleep(2.0)
            _, gray = self.snap()
            if find(gray, self.tpl, "raids_close"):
                break
            again = find(gray, self.tpl, "return_top")
            if not again:
                break
            x, y = again[0], again[1]
            self.m.log("магазин: Return не нажался — жму ещё раз")
        self.close_raids_menu(60)

    def still_in_raid(self):
        """Персонаж в рейде Махито (маркеры целей или босс на экране) — через макрос рейда, если он это умеет."""
        check = getattr(self.m, "in_raid", None)
        if not check:
            return False
        for _ in range(3):                   # маркеры появляются не сразу после загрузки — пару раз посмотреть
            try:
                img, _ = self.snap()
                if check(img):
                    return True
            except Exception:
                return False
            time.sleep(1.0)
        return False

    def close_raids_menu(self, timeout):
        """Меню Raids/Join после выхода из рейда: крестик. Сразу после загрузки клик может не пройти —
        жмём, пока меню не закроется."""
        (x, y, _), _, gray = self.wait_for("raids_close", timeout)
        for _ in range(8):
            time.sleep(1.0)
            self.click_at(x, y, gray)
            time.sleep(1.0)
            _, gray = self.snap()
            hit = find(gray, self.tpl, "raids_close")
            if not hit:
                return
            x, y = hit[0], hit[1]
        raise StepFailed("меню Raids не закрывается крестиком")

    def respawn(self):
        """Респавн: Esc → кнопка Respawn в меню Roblox → Enter (подтверждение).
        Клавиша R в меню срабатывает не всегда, поэтому кнопку ищем и кликаем."""
        self.m.release()
        pydirectinput.press("esc")
        try:
            (x, y, _), _, gray = self.wait_for("rbx_respawn", 3, every=0.2)
        except StepFailed:
            self.m.log("респавн: меню Roblox не открылось — жму R, Enter вслепую")
            for key in ("r", "enter"):
                pydirectinput.press(key)
                time.sleep(0.6)
            return False
        self.click_at(x, y, gray)
        time.sleep(0.8)
        pydirectinput.press("enter")
        time.sleep(0.8)
        self.close_rbx_menu()
        return True

    def close_rbx_menu(self):
        """Меню Roblox (Esc) осталось открытым — закрыть."""
        _, gray = self.snap()
        if find(gray, self.tpl, "rbx_respawn"):
            pydirectinput.press("esc")
            time.sleep(0.6)

    def to_world(self):
        _, gray = self.snap()
        if not find(gray, self.tpl, "menu_start"):      # пришли через респавн — сначала из лобби
            def reclose(img, g):                       # меню Raids открылось снова — закрыть
                if find(g, self.tpl, "raids_close"):
                    self.close_raids_menu(1)
                    return True
                return False
            (x, y, _), _, gray = self.wait_for("lobby_return", 30, also={"raids": reclose})
            self.click_at(x, y, gray)
        (x, y, _), _, gray = self.wait_for("menu_start", 60)
        time.sleep(0.5)
        self.click_at(x, y, gray)
        time.sleep(4)            # мир прогружается

    def track(self):
        time.sleep(1)
        if "tp_label" not in self.tpl:
            # без телепорта: метка Global Shop сохраняется между заходами — если маркер уже виден, карта не нужна
            _, gray = self.snap()
            if find(gray, self.tpl, "marker"):
                self.m.log("магазин: метка уже стоит — иду")
                return
        if not self.open_map():
            raise StepFailed("карта не открылась (M)")
        time.sleep(0.8)          # карта доезжает
        _, gray = self.snap()
        labels = [self.tpl["map_label"]] + ([self.tpl["map_label2"]] if "map_label2" in self.tpl else [])
        hit = find_map(gray, labels)
        if hit is None:
            p = self.save_snap("map")
            raise StepFailed(f"на карте не нашёл подпись Global Shop (снимок {p.name})")
        x, y, score, sc = hit
        self.m.log(f"магазин: подпись Global Shop на карте ({x:.0f},{y:.0f}) совпадение {score:.2f}, масштаб {sc:.2f}")
        tracked = False
        # значок NPC над подписью; не открылась карточка — пробуем по самой подписи
        for cx, cy in ((x, y - 55 * sc), (x, y)):
            self.click_at(cx, cy, gray)
            try:
                (tx, ty, _), _, g2 = self.wait_for("map_track", 3)
            except StepFailed:
                continue
            self.click_at(tx, ty, g2)
            tracked = True
            break
        if not tracked:
            # кнопки Track нет — скорее всего, магазин уже отслеживается (кнопка выглядит иначе)
            self.save_snap("map")
            self.m.log("магазин: кнопки Track не видно — похоже, метка уже стоит")
        time.sleep(0.5)
        teleported = self.teleport_near()
        _, gray = self.snap()
        ret = find(gray, self.tpl, "map_return")
        if ret:
            self.click_at(ret[0], ret[1], gray)
        elif not teleported:
            pydirectinput.press("m")
        time.sleep(1.5)
        return teleported

    def teleport_near(self):
        """Точка телепорта Jujutsu Tech рядом с магазином: после главного меню персонаж появляется
        в разных местах, а отсюда дорога к магазину всегда одна. True — телепортировались."""
        if "tp_label" not in self.tpl:
            return False
        _, gray = self.snap()
        hit = find_map(gray, [self.tpl["tp_label"]])
        if hit is None:
            p = self.save_snap("tp_map")
            self.m.log(f"магазин: на карте нет Jujutsu Tech — иду без телепорта (снимок {p.name})")
            return False
        x, y, score, sc = hit
        for cx, cy in ((x, y - TP_ICON_DY * sc), (x, y)):
            self.click_at(cx, cy, gray)
            try:
                (tx, ty, _), _, g2 = self.wait_for("tp_button", 3)
            except StepFailed:
                continue
            self.click_at(tx, ty, g2)
            self.m.log(f"магазин: телепорт к Jujutsu Tech ({score:.2f})")
            time.sleep(4)            # полёт и приземление
            return True
        p = self.save_snap("tp_card")
        self.m.log(f"магазин: у Jujutsu Tech нет кнопки Teleport — иду без телепорта (снимок {p.name})")
        return False

    def open_map(self):
        """Открыть карту. M жмём, только когда карты нет (повторное M её закрывает)."""
        for _ in range(6):       # M может не сработать, пока мир догружается
            _, gray = self.snap()
            if find(gray, self.tpl, "map_return"):
                return True
            if find(gray, self.tpl, "rbx_resume"):
                self.m.log("магазин: открыто меню Roblox — закрываю (Esc)")
                pydirectinput.press("esc")
                time.sleep(1)
                continue
            pydirectinput.press("m")
            time.sleep(1.5)
        _, gray = self.snap()
        return bool(find(gray, self.tpl, "map_return"))

    def reteleport(self):
        """Карта → телепорт к Jujutsu Tech ещё раз. True — телепортировались."""
        if not self.open_map():
            return False
        time.sleep(0.8)
        tp = self.teleport_near()
        _, g = self.snap()
        ret = find(g, self.tpl, "map_return")
        if ret:
            self.click_at(ret[0], ret[1], g)
        elif not tp:
            pydirectinput.press("m")
        time.sleep(1.5)
        return tp

    def walk(self):
        """К жёлтому маркеру магазина, пока не появится подсказка «F Global Shop»."""
        a = self.a
        start = time.time()
        end = start + a.shop_walk_max
        last_jump = lost = last_f = 0.0
        turns = 0
        retp = 0                       # сколько раз телепортировались заново (застрял / упал в канал)
        next_detour = start + 8
        detours = 0                    # обходов подряд: маркер виден, а дойти не можем
        for_restock = datetime.now().minute >= 50     # идём к рестоку :00 (а не ручной прогон)
        probe = 0                      # какой шаг обхода у NPC следующий (PROBES)
        hist = []                      # (время, x, y) маркера — заметить, что упёрлись
        try:
            routed = self.route()
            if routed:
                next_detour = time.time() + 25
            while time.time() < end:
                self.check_running()
                n = datetime.now()
                if for_restock and n.minute < 50 and (n.minute > 0 or n.second > 40):
                    # ресток прошёл, Global Crate раскупают за секунды — дальше идти незачем
                    raise StepFailed("ресток уже прошёл — в магазин поздно")
                img, gray = self.snap()
                if find(gray, self.tpl, "prompt"):
                    self.m.release()
                    time.sleep(0.3)
                    pydirectinput.press("f")
                    time.sleep(1.5)
                    # первое F открывает диалог NPC («see the Global Shop?» Yes/Leave), F ещё раз — Yes
                    if not self.open_menu():
                        raise StepFailed("меню магазина не открылось после диалога NPC")
                    return
                mk = find(gray, self.tpl, "marker")
                now = time.time()
                if mk is None:
                    # маркер не виден: вблизи он пропадает (чуть назад), а если за кадром — крутим камеру
                    lost = lost or now
                    if now - last_f > 3:
                        # вблизи подсказка F бывает не видна (другой игрок у NPC, ракурс) — жмём F вслепую:
                        # F — диалог продавца, ещё F — Yes
                        last_f = now
                        self.m.release()
                        pydirectinput.press("f")
                        time.sleep(1.0)
                        pydirectinput.press("f")
                        time.sleep(1.5)
                        _, g2 = self.snap()
                        if find(g2, self.tpl, "shop_header"):
                            self.m.log("магазин: меню открылось по F без подсказки")
                            return
                    if now - lost > 20 and retp < 2:
                        # маркера давно нет — застрял (например, упал в канал у точки телепорта):
                        # телепорт к Jujutsu Tech заново и дорога сначала
                        retp += 1
                        self.m.release()
                        self.m.log(f"магазин: маркера нет {now - lost:.0f} с — телепорт к Jujutsu Tech заново")
                        # метку игра снимает, когда подошли к магазину вплотную, — ставим её заново
                        try:
                            tp = self.track()
                        except StepFailed as e:
                            self.m.log(f"магазин: метку заново не поставил ({e}) — только телепорт")
                            tp = self.reteleport()
                        if tp:
                            end = max(end, time.time() + 40)
                            routed = self.route()
                        lost = 0.0
                        detours = 0
                        turns = 0
                        probe = 0
                        hist = []
                        next_detour = time.time() + (25 if routed else 8)
                        continue
                    if routed and probe < 3 * len(self.PROBES) and now - lost > 0.5:
                        # маркер скрылся вблизи — продавец рядом: короткие шаги, пока не появится F
                        key, sec = self.PROBES[probe % len(self.PROBES)]
                        probe += 1
                        self.press_keys(key, sec)
                        time.sleep(0.3)
                        continue
                    if now - lost > 3.5:
                        # маркер пропал (вблизи он скрывается) — короткая спираль: поворот камеры и шаг,
                        # пока не появится маркер или подсказка F
                        self.m.release()
                        self.turn_camera()
                        turns += 1
                        if turns % 6 == 1:
                            self.m.log("магазин: маркера не видно — ищу вокруг (поворот + шаг)")
                        step = min(0.4 + 0.15 * turns, 1.5)
                        self.m.hold({"w"})
                        stop = time.time() + step
                        while time.time() < stop:
                            _, g2 = self.snap()
                            if find(g2, self.tpl, "prompt") or find(g2, self.tpl, "marker"):
                                break
                            time.sleep(0.05)
                        self.m.release()
                    elif now - lost > 2:
                        self.m.hold({"s"})
                    time.sleep(0.1)
                    continue
                lost = 0.0
                if mk[1] / gray.shape[0] > 0.85:
                    # маркер прижат к нижнему краю — он позади: разворачиваем камеру, а не идём от него
                    self.m.release()
                    self.turn_camera()
                    turns += 1
                    if turns % 6 == 1:
                        self.m.log("магазин: маркер позади — разворачиваю камеру")
                    next_detour = time.time() + 8
                    continue
                x = mk[0] / gray.shape[1]
                keys = {"w"}
                if x < 0.42:
                    keys.add("a")
                elif x > 0.58:
                    keys.add("d")
                if now > next_detour:
                    # идём уже долго и не дошли — может, упёрлись: секунду в обход и снова к маркеру
                    detours += 1
                    if detours > 3 and retp < 2:
                        # обходы не помогают (упёрлись в скалу) — телепорт заново и дорога по каналу
                        retp += 1
                        self.m.release()
                        self.m.log("магазин: 3 обхода не помогли — телепорт к Jujutsu Tech заново")
                        if self.reteleport():
                            end = max(end, time.time() + 40)
                            routed = self.route()
                        lost = 0.0
                        turns = probe = detours = 0
                        hist = []
                        next_detour = time.time() + (25 if routed else 8)
                        continue
                    side = "a" if x > 0.5 else "d"
                    if detours % 2 == 0:
                        side = "d" if side == "a" else "a"     # в ту же сторону не помогло — в другую
                    self.m.log(f"магазин: долго иду — обхожу ({'S+' + side.upper()})")
                    self.m.hold({"s", side})
                    time.sleep(1.0)
                    next_detour = time.time() + 8
                    continue
                hist = [h for h in hist if now - h[0] < 1.5] + [(now, mk[0], mk[1])]
                if routed and probe < 3 * len(self.PROBES) and now - hist[0][0] > 1.2 and \
                        max(h[1] for h in hist) - min(h[1] for h in hist) < 15 and \
                        max(h[2] for h in hist) - min(h[2] for h in hist) < 15:
                    # маркер замер — упёрлись (у NPC в ящики): шаг в сторону
                    key, sec = self.PROBES[probe % len(self.PROBES)]
                    probe += 1
                    self.m.release()
                    self.press_keys(key, sec)
                    time.sleep(0.3)
                    hist = []
                    continue
                self.m.hold(keys)
                # после заученного пути прыжки только снизу (маркер высоко — сидим в канале)
                if (not routed or mk[1] / gray.shape[0] < 0.35) and now - last_jump >= a.jump_pause:
                    for i in range(a.jump_count):
                        if i:
                            time.sleep(a.jump_gap)
                        pydirectinput.press("space")
                    last_jump = time.time()
                time.sleep(0.05)
            raise StepFailed(f"не дошёл до магазина за {a.shop_walk_max:.0f} с")
        finally:
            self.m.release()

    def scroll_list(self, clicks):
        """Прокрутить список товаров магазина колесом мыши (минус — вниз)."""
        import pyautogui
        try:
            from winutil import client_rect
        except ImportError:
            from raid_macro import client_rect
        x0, y0, w, h = client_rect(self.m.hwnd)
        pydirectinput.moveTo(x0 + w // 2, y0 + int(h * 0.45))
        time.sleep(0.05)
        pyautogui.scroll(clicks * 120)

    def turn_camera(self, dx=300):
        """Повернуть камеру (правая кнопка + сдвиг мыши на dx px; 300 — примерно 60°, минус — влево)."""
        try:
            from winutil import client_rect
        except ImportError:
            from raid_macro import client_rect
        x0, y0, w, h = client_rect(self.m.hwnd)
        pydirectinput.moveTo(x0 + w // 2, y0 + h // 2)
        pydirectinput.mouseDown(button="right")
        time.sleep(0.05)
        steps = max(1, abs(dx) // 60)
        for _ in range(steps):
            pydirectinput.moveRel(int(dx / steps), 0, relative=True)
            time.sleep(0.02)
        pydirectinput.mouseUp(button="right")
        time.sleep(0.4)

    def level_camera(self):
        """Выставить обычный наклон камеры (~10° вниз), каким бы он ни был: до упора вниз (Roblox
        ограничивает наклон 80°), потом вверх на известный угол (по вертикали ~0.385° на px)."""
        try:
            from winutil import client_rect
        except ImportError:
            from raid_macro import client_rect
        x0, y0, w, h = client_rect(self.m.hwnd)
        self.m.release()
        pydirectinput.moveTo(x0 + w // 2, y0 + h // 2)
        pydirectinput.mouseDown(button="right")
        try:
            time.sleep(0.05)
            for dy in [50] * 12 + [-30] * 6:
                pydirectinput.moveRel(0, dy, relative=True)
                time.sleep(0.02)
        finally:
            pydirectinput.mouseUp(button="right")
        time.sleep(0.4)

    def press_keys(self, keys, sec, jump=False):
        """Держать клавиши sec секунд (с прыжками каждые 0.25 с, если jump)."""
        self.m.hold(set(keys))
        stop = time.time() + sec
        while time.time() < stop:
            if jump:
                pydirectinput.press("space")
            time.sleep(0.25 if jump else 0.05)
        self.m.release()

    def route(self):
        """Заученная дорога от точки телепорта Jujutsu Tech. Напрямик к магазину не пройти — мешает дом
        на сваях; с прыжками персонаж улетает куда попало. Поэтому: к маркеру пешком до дома, вправо в канал,
        по каналу на восток, прыжок на северный берег — оттуда магазин рядом. True — путь пройден."""
        self.level_camera()      # камера могла остаться заваленной вверх/вниз — маркер и дорогу не видно
        # 1. камера на маркер (после телепорта он у правого края экрана)
        for _ in range(12):
            self.check_running()
            _, g = self.snap()
            mk = find(g, self.tpl, "marker")
            if mk is None or mk[1] / g.shape[0] > 0.85:
                self.turn_camera(300)     # не виден или прижат к низу (позади) — по x наводиться нельзя
                continue
            x = mk[0] / g.shape[1]
            if abs(x - 0.57) < 0.06:
                break
            self.turn_camera(int(max(-400, min(400, (x - 0.57) / 0.0027))))
        else:
            self.m.log("магазин: не навёл камеру на маркер — путь по каналу пропущен")
            return False
        # 2. к маркеру без прыжков, пока не упрёмся в дом (маркер на экране замирает)
        t0 = time.time()
        hist = []
        try:
            while time.time() - t0 < 10:
                self.check_running()
                _, g = self.snap()
                if find(g, self.tpl, "prompt"):
                    return True
                mk = find(g, self.tpl, "marker")
                keys = {"w"}
                now = time.time()
                if mk:
                    x = mk[0] / g.shape[1]
                    if x < 0.42:
                        keys.add("a")
                    elif x > 0.62:
                        keys.add("d")
                    hist.append((now, mk[0], mk[1]))
                self.m.hold(keys)
                recent = [h for h in hist if now - h[0] < 1.2]
                if now - t0 > 3 and len(recent) >= 4 and \
                        max(h[1] for h in recent) - min(h[1] for h in recent) < 15 and \
                        max(h[2] for h in recent) - min(h[2] for h in recent) < 15:
                    break
                time.sleep(0.05)
        finally:
            self.m.release()
        time.sleep(0.3)
        # 3. назад и вправо с прыжком — в канал
        self.press_keys("s", 1.0)
        time.sleep(0.5)
        self.press_keys("d", 1.2, jump=True)
        time.sleep(0.6)
        # 4. по каналу на восток к маркеру (он высоко на берегу) с прыжками — на берег выпрыгиваем там,
        # где стенка ниже; на берегу маркер опускается к середине экрана
        if not self.canal():
            return False
        self.m.log("магазин: путь по каналу пройден — дальше по маркеру")
        return True

    def canal(self):
        """Из канала на северный берег у магазина, по маркеру. True — на берегу (маркер на уровне глаз)."""
        t0 = time.time()
        last_jump = 0.0
        miss = 0
        try:
            while time.time() - t0 < 12:
                self.check_running()
                _, g = self.snap()
                if find(g, self.tpl, "prompt"):
                    return True
                mk = find(g, self.tpl, "marker")
                if mk is None:
                    miss += 1
                    if miss > 3:
                        self.m.release()
                        self.turn_camera(300)
                        miss = 0
                    time.sleep(0.1)
                    continue
                miss = 0
                x, y = mk[0] / g.shape[1], mk[1] / g.shape[0]
                if y > 0.4 and time.time() - t0 > 1:
                    return True
                if x < 0.3 or x > 0.7:
                    self.m.release()
                    self.turn_camera(int(max(-400, min(400, (x - 0.5) / 0.0027))))
                    continue
                keys = {"w"}
                if x < 0.44:
                    keys.add("a")
                elif x > 0.56:
                    keys.add("d")
                self.m.hold(keys)
                now = time.time()
                if now - last_jump > 0.7:
                    pydirectinput.press("space")
                    last_jump = now
                time.sleep(0.05)
            return False
        finally:
            self.m.release()

    # подход к NPC вплотную: у ящиков рядом с продавцом персонаж упирается, а подсказка F появляется,
    # только если обойти его сбоку — пробуем короткие шаги по очереди
    PROBES = (("a", 0.08), ("w", 0.2), ("d", 0.16), ("w", 0.2), ("s", 0.3), ("a", 0.15), ("w", 0.2))

    # ---- у магазина

    def open_menu(self):
        """Открыть меню магазина (стоим рядом). True — открыто."""
        for _ in range(3):
            _, gray = self.snap()
            if find(gray, self.tpl, "shop_header"):
                return True
            pydirectinput.press("f")
            time.sleep(1.5)
        _, gray = self.snap()
        return bool(find(gray, self.tpl, "shop_header"))

    def close_menu(self):
        _, gray = self.snap()
        hit = find(gray, self.tpl, "raids_close")
        if hit:
            self.click_at(hit[0], hit[1], gray)

    def tick(self):
        """Один шаг, пока стоим у магазина: к :59 открыть меню и ждать ресток, в остальное время — анти-AFK."""
        now = datetime.now()
        if (now.minute >= 59 or now.minute <= 2) and self.done_hour != self.target():   # :00–:02 — дошли позже
            self.buy_cycle()
            return
        if time.time() - self.last_jump > 120:
            pydirectinput.press("space")
            self.last_jump = time.time()
        self.state = f"у магазина, жду {now.hour + 1 if now.hour < 23 else 0:02d}:00"
        time.sleep(1)

    def buy_cycle(self):
        """Ждать ресток в меню магазина и скупить ящики."""
        target = self.target()
        self.state = "в меню магазина, жду ресток"
        if not self.open_menu():
            self.fail("меню магазина", "не открылось (F) — персонаж отошёл от магазина?")
            self.done_hour = target
            self.just_bought = True      # покупки не было, но час закрыт — дальше бесконечный рейд / Махито
            return
        owned_before = None
        # ждём, пока таймер дойдёт до нуля (или перескочит на ~59:xx — ресток уже был)
        last_t = None
        deadline = time.time() + 150
        while time.time() < deadline:
            self.check_running()
            img, gray = self.snap()
            owned_before = owned_before or read_owned(img)
            t = read_timer(img)
            if t is not None:
                if t == 0 or (last_t is not None and last_t <= 30 and t >= 3000):
                    break
                if last_t is None and t >= 3000 and datetime.now().minute <= 2:
                    break      # пришли уже после рестока (дорога затянулась) — покупаем сразу
                last_t = t
            elif datetime.now().minute == 0:
                break          # таймер не читается — по часам ПК
            if not find(gray, self.tpl, "shop_header"):
                self.open_menu()
            time.sleep(0.1)
        self.m.log("магазин: ресток — ищу Global Crate")
        self.state = "ресток, покупаю"
        self.save_snap("menu")           # как выглядел магазин в момент рестока
        # баланс «до» — на момент рестока: пока ждали, токены могли уйти на другое (покупка вручную)
        img, _ = self.snap()
        owned_before = read_owned(img) or owned_before
        clicks = self.buy_crates(owned_before)
        time.sleep(1.5)
        img, _ = self.snap()
        owned = read_owned(img)
        t_end = time.time() + 6
        while clicks and owned_before and owned in (None, owned_before) and time.time() < t_end:
            time.sleep(0.5)                      # баланс обновляется с задержкой — ждём, пока спишется
            img, _ = self.snap()
            owned = read_owned(img) or owned
        if clicks:
            self.save_snap("after_buy")          # магазин после покупки — сверить с расходом токенов
        # сколько куплено на самом деле — по расходу токенов (ящик 1000); не прочиталось — по подтверждениям
        if not clicks:
            bought = 0                           # ничего не нажимали — расход токенов не наш
        elif owned_before and owned is not None and 0 <= owned_before - owned <= MAX_CRATES * 1000:
            bought = (owned_before - owned) // 1000
        else:
            bought = clicks
        self.stats.add(bought, owned)
        self.m.log(f"магазин: куплено Global Crate {bought} (токенов {owned_before or '?'} → {owned or '?'}) | "
                   f"{self.stats.text().splitlines()[0]}")
        self.done_hour = target
        self.state = f"у магазина, куплено в этот раз: {bought}"
        self.just_bought = True

    def buy_crates(self, owned_before=None):
        """Скупка: доступные карточки Global Crate → цена → Confirm. Возвращает, сколько куплено."""
        bought = 0                     # окон Confirm, закрывшихся после нажатия
        spent = None                   # куплено по расходу токенов (точнее, но баланс обновляется с задержкой)
        conf_since = None              # с какого момента висит окно Confirm
        last_buy = 0.0
        seen = 0                       # сколько карточек Global Crate было видно (доступных или серых)
        scrolls = 0
        snapped = False
        restocked = None               # когда карточки после рестока появились
        end = time.time() + self.a.shop_buy_sec
        while time.time() < end:
            img, gray = self.snap()
            own = read_owned(img)
            if owned_before and own and own <= owned_before and (owned_before - own) % 1000 == 0:
                spent = (owned_before - own) // 1000
            if spent is not None and spent >= MAX_CRATES:
                break
            fail = find(gray, self.tpl, "buy_failed")
            if fail:
                # «Purchase Failed» — сервер покупку не принял (обычно ящики уже разобрали); закрыть и смотреть дальше
                self.m.log("магазин: покупка не прошла (Purchase Failed) — Okay")
                self.click_at(fail[0], fail[1], gray)
                conf_since = None
                time.sleep(0.6)
                continue
            conf = find(gray, self.tpl, "confirm")
            if conf:
                if not snapped:
                    snapped = True
                    self.save_snap("confirm")     # что было на экране при первом Confirm
                conf_since = conf_since or time.time()
                if time.time() - conf_since > 4:
                    # окно не принимает Confirm — закрыть (Cancel правее) и нажать цену заново
                    self.m.log("магазин: окно подтверждения зависло — Cancel и ещё раз")
                    self.click_at(conf[0] + CANCEL_DX, conf[1], gray)
                    conf_since = None
                    time.sleep(0.6)
                    continue
                # жмём несколько раз — игра может не принять первый клик; покупка засчитана, когда окно закрылось
                for _ in range(3):
                    self.click_at(conf[0], conf[1], gray)
                    time.sleep(0.12)
                time.sleep(0.4)
                continue
            if conf_since:
                conf_since = None
                bought += 1
                last_buy = time.time()
            if bought >= MAX_CRATES:
                if spent is None or not owned_before:
                    break
                if time.time() - last_buy < 2.5:   # баланс ещё может обновиться — лишнего не нажимаем
                    time.sleep(0.2)
                    continue
            cards = crates(gray, self.tpl)
            seen = max(seen, len(cards))
            avail = [c for c in cards if c[2]]
            if not avail:
                if restocked is None:
                    t = read_timer(img)        # во время «Restocking...» таймера нет и список пуст — крутить рано
                    if t is not None and t >= 3000:
                        restocked = time.time()
                if not cards and scrolls < 6 and restocked and time.time() - restocked > 1.0:
                    # Global Crate не на виду — список товаров прокручивается (справа полоса): вниз, потом обратно
                    self.scroll_list(-4 if scrolls < 3 else 4)
                    scrolls += 1
                    time.sleep(0.4)
                    if scrolls == 3:
                        self.save_snap("menu_scrolled")   # что ниже в списке
                    continue
                time.sleep(0.15)
                continue
            x, y, _ = avail[0]
            self.click_at(x, y + PRICE_DY, gray)
            time.sleep(0.25)
        _, gray = self.snap()
        conf = find(gray, self.tpl, "confirm")
        if conf:                       # время вышло, а окно висит — закрыть, иначе не закроется магазин
            self.click_at(conf[0] + CANCEL_DX, conf[1], gray)
            time.sleep(0.6)
            _, gray = self.snap()
        fail = find(gray, self.tpl, "buy_failed")
        if fail:
            self.click_at(fail[0], fail[1], gray)
            time.sleep(0.6)
        bought = max(bought, spent or 0)
        if bought == 0:                # ничего не купили — что было на экране (нет в продаже / серые / не нашёл)
            p = self.save_snap("no_crate")
            self.m.log(f"магазин: ящик не купился, карточек Global Crate было видно: {seen} (снимок {p.name})")
        return bought

    def status(self):
        return f"Магазин: {self.state}\n{self.stats.text()}"


def test_mode(files):
    tpl = load_templates()
    for f in files:
        bgr = cv2.imread(f)
        if bgr is None:
            continue
        img = vision.normalize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        hits = [f"{n} ({h[2]:.2f})" for n in ROI if n != "crate_title" and (h := find(gray, tpl, n))]
        parts = [", ".join(hits) or "ничего"]
        cr = crates(gray, tpl)
        if cr:
            parts.append("ящики: " + ", ".join(f"x={x:.0f} {'доступен' if ok else 'серый'}" for x, _, ok in cr))
        if find(gray, tpl, "shop_header"):
            t = read_timer(img)
            parts.append(f"ресток через {t // 60}:{t % 60:02d}" if t is not None else "таймер не прочитан")
            parts.append(f"токенов {read_owned(img)}")
        print(f"{Path(f).name}: " + "; ".join(parts))


if __name__ == "__main__":
    import sys
    test_mode(sys.argv[1:])
