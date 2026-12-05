"""Цветовой знак и его однократное применение на моторной шине 50 Гц."""
import cv2
import numpy as np


STRUCTURE = np.ones((3, 3), np.uint8)


def _largest(mask):
    compact = cv2.morphologyEx(mask, cv2.MORPH_OPEN, STRUCTURE)
    count, _, stats, _ = cv2.connectedComponentsWithStats(compact, connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def detect_event(rgb):
    """По готовому RGB8 всего кадра вернуть 'green', 'red' или None."""
    if rgb.shape != (216, 384, 3) or rgb.dtype != np.uint8:
        raise ValueError("Нужен готовый RGB8 размером 384×216")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 125, 80), (4, 255, 255))
    red |= cv2.inRange(hsv, (176, 125, 80), (179, 255, 255))
    green = cv2.inRange(hsv, (55, 125, 80), (65, 255, 255))
    red_area, green_area = _largest(red), _largest(green)
    if green_area >= 80 and green_area >= 2 * red_area:
        return "green"
    if red_area >= 80 and red_area >= 2 * green_area:
        return "red"
    return None


class EventOverride:
    """Один экземпляр на маршрут. step вызывается для каждого моторного такта."""

    def __init__(self):
        self.start_tick = None
        self.frame_id = None
        self.sign = None
        self.last_tick = None
        self.last_frame = None

    def step(self, tick, selected_frame_id, sign, base_yaw):
        if self.last_tick is not None and tick != self.last_tick + 1:
            raise ValueError("Требуются последовательные моторные такты")
        self.last_tick = tick
        if sign not in (None, "green", "red") or (selected_frame_id is None and sign is not None):
            raise ValueError("Знаку нужен реально выбранный кадр")
        if selected_frame_id is not None:
            if self.last_frame is not None and selected_frame_id < self.last_frame:
                raise ValueError("Номера принятых кадров должны монотонно возрастать")
            fresh = self.last_frame != selected_frame_id
            self.last_frame = selected_frame_id
            if self.start_tick is None and fresh and sign is not None:
                self.start_tick, self.frame_id, self.sign = tick, selected_frame_id, sign
        active = self.start_tick is not None and tick - self.start_tick < 2
        if active:
            return (0.30 if self.sign == "green" else -0.30), True
        return float(base_yaw), False
