"""Windows: python rivals.py. Hold right mouse to aim; F8 stops the session."""
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk

import psutil
import win32api
import win32con as wc
import win32gui as gui
import win32process
from wgcapture import Capturer, CaptureTimeoutError, WindowMinimizedError, list_windows

MODEL = Path(__file__).resolve().with_name('RivalsBest.pt')
MODEL_SHA256 = '4e6d582d3701ab6d7f76313fc50a4bbb1280222046caed572a75564eb4944267'
CONFIDENCE = 0.40
IMAGE_SIZE = 640
SHOT_CONFIDENCE = 0.65
SHOT_INTERVAL = 0.15  # seconds between clicks
KEY_COLOR = '#ff00ff'


def load_model():
    if not MODEL.is_file():
        raise FileNotFoundError('Put RivalsBest.pt next to rivals.py.')
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError('RivalsBest.pt does not match the supplied checkpoint. Loading canceled.')
    # This particular checkpoint stores a YOLOv8 network, not just a state dict.
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
    import torch
    from torch import nn
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.nn.modules import Bottleneck, C2f, DFL, SPPF, Concat, Conv, Detect

    layers = [set, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d,
              nn.MaxPool2d, nn.Upsample, DetectionModel, Bottleneck, C2f, DFL, SPPF,
              Concat, Conv, Detect]
    with torch.serialization.safe_globals(layers):
        return YOLO(str(MODEL))


def enable_dpi():
    try:
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except AttributeError:
        pass
    ctypes.windll.user32.SetProcessDPIAware()


def client_rect(hwnd):
    x, y = gui.ClientToScreen(hwnd, (0, 0))
    _, _, w, h = gui.GetClientRect(hwnd)
    return x, y, w, h


def client_image(frame, hwnd, rect):
    # WGC includes the caption but usually not the invisible resize borders.
    x, y, w, h = rect
    fh, fw = frame.shape[:2]
    if (fw, fh) == (w, h):
        return frame
    bounds = wintypes.RECT()
    hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd), 9, ctypes.byref(bounds), ctypes.sizeof(bounds))
    left, top = (x - bounds.left, y - bounds.top) if hr == 0 else (0, fh - h)
    if fw < w or fh < h or fw - w > 64 or fh - h > 200:
        return None  # A pre-resize frame must not drive input at the new size.
    left = max(0, min(left, fw - w))
    top = max(0, min(top, fh - h))
    return frame[top:top+h, left:left+w].copy()


def choose_target(boxes, w, h, radius):
    # Class 0 is a friendly marker, class 1 a generic avatar. A marker may be
    # just above the avatar rather than inside its bounding box.
    markers = [((l+r)/2, (t+b)/2) for l, t, r, b, _, cls in boxes if cls == 0]
    best = None
    distance = radius
    for i, (l, t, r, b, _, cls) in enumerate(boxes):
        if cls != 1 or r <= l or b <= t:
            continue
        if any(l <= mx <= r and t - (b-t)*0.4 <= my <= b for mx, my in markers):
            continue
        dx = (l+r)/2 - w/2
        dy = t + (b-t)*0.4 - h/2
        d = math.hypot(dx, dy)
        if d <= distance:
            distance, best = d, (i, dx, dy)
    return best


def aim_step(target, gain):
    if target is None:
        return 0, 0
    _, dx, dy = target
    d = math.hypot(dx, dy)
    if d <= 2:
        return 0, 0
    factor = min(gain, 32 / d)
    return round(dx * factor), round(dy * factor)


def centered(target, boxes):
    if target is None:
        return False
    index, dx, dy = target
    l, t, r, b, score, cls = boxes[index]
    return (cls == 1 and score >= SHOT_CONFIDENCE
            and abs(dx) <= (r-l)*0.25 and abs(dy) <= (b-t)*0.25)


def down(key):
    return bool(win32api.GetAsyncKeyState(key) & 0x8000)


def active(hwnd, pid):
    return (gui.GetForegroundWindow() == hwnd and gui.IsWindowVisible(hwnd)
            and not gui.IsIconic(hwnd) and win32process.GetWindowThreadProcessId(hwnd)[1] == pid)


@dataclass(frozen=True)
class State:
    status: str
    size: tuple = ()
    boxes: tuple = ()
    target: tuple | None = None
    timestamp: float = 0.0


class Session:
    def __init__(self, hwnd, pid, radius, gain, auto_shoot=False):
        self.hwnd, self.pid = hwnd, pid
        self.auto_shoot = auto_shoot
        self.next_shot = 0.0
        self.radius, self.gain = radius, gain
        self.stop = threading.Event()
        self.state = State('Loading RivalsBest.pt…')
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        try:
            model = load_model()
            if not self.stop.is_set():
                self.watch(model)
        except Exception as exc:
            self.state = State(f'{type(exc).__name__}: {exc}')
        finally:
            if self.stop.is_set():
                self.state = State('Stopped.')

    def shoot(self, target, boxes, rect, frame_start):
        now = time.perf_counter()
        if (not self.auto_shoot or now < self.next_shot or now - frame_start >= 0.20
                or not centered(target, boxes) or self.stop.is_set()
                or not down(wc.VK_RBUTTON) or down(wc.VK_LBUTTON) or down(wc.VK_F8)
                or not active(self.hwnd, self.pid) or client_rect(self.hwnd) != rect):
            return
        # Mouse clicks are global, so a foreground check alone isn't enough on
        # multi-monitor desktops or when another window covers the game.
        pos = gui.GetCursorPos()
        x, y, w, h = rect
        if not (x <= pos[0] < x+w and y <= pos[1] < y+h):
            return
        hit = gui.WindowFromPoint(pos)
        if not hit or gui.GetAncestor(hit, 2) != self.hwnd:
            return
        # Send a complete click, never leave the left button held across frames.
        win32api.mouse_event(wc.MOUSEEVENTF_LEFTDOWN | wc.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        self.next_shot = time.perf_counter() + SHOT_INTERVAL

    def watch(self, model):
        hwnd = self.hwnd
        with Capturer(hwnd, cursor=False, border=False) as capture:
            while not self.stop.is_set():
                if not gui.IsWindow(hwnd) or win32process.GetWindowThreadProcessId(hwnd)[1] != self.pid:
                    self.state = State('Window closed. Refresh the list.')
                    return
                if not active(hwnd, self.pid):
                    self.state = State('Paused. Switch to the selected window.')
                    self.stop.wait(0.08)
                    continue
                rect = client_rect(hwnd)
                w, h = rect[2:]
                if min(w, h) <= 0:
                    self.stop.wait(0.05)
                    continue
                try:
                    frame = capture.grab(timeout=0.2, new_frame=True, format='bgr')
                except (CaptureTimeoutError, WindowMinimizedError):
                    self.state = State('Waiting for a new frame…')
                    self.stop.wait(0.02)
                    continue
                start = time.perf_counter()
                image = client_image(frame, hwnd, rect)
                if image is None:
                    self.state = State('Waiting for capture size to match. Try windowed mode.')
                    continue
                result = model.predict(image, imgsz=IMAGE_SIZE, conf=CONFIDENCE, verbose=False)[0]
                boxes = tuple(result.boxes.data.cpu().tolist()) if result.boxes is not None else ()
                target = choose_target(boxes, w, h, self.radius)
                now = time.perf_counter()
                elapsed = max(0.001, now - start)
                if self.stop.is_set() or not active(hwnd, self.pid) or rect != client_rect(hwnd):
                    continue
                dx, dy = aim_step(target, self.gain)
                held = down(wc.VK_RBUTTON)
                if (dx or dy) and held and elapsed < 0.20 and not self.stop.is_set() and not down(wc.VK_F8):
                    win32api.mouse_event(wc.MOUSEEVENTF_MOVE, dx, dy, 0, 0)
                if held and self.auto_shoot:
                    self.shoot(target, boxes, rect, start)
                mode = 'Hold RMB' if not held else ('Tracking' if target else 'Searching')
                if self.auto_shoot:
                    mode += ' + Auto'
                if elapsed >= 0.20:
                    mode = 'Slow frame — paused'
                self.state = State(f'{mode}  ·  {1000*elapsed:.0f} ms  ·  F8 stops', (w, h), boxes, target, now)


class Hud:
    def __init__(self, root):
        top = self.top = tk.Toplevel(root)
        top.withdraw()
        top.overrideredirect(True)
        top.configure(bg=KEY_COLOR)
        top.attributes('-transparentcolor', KEY_COLOR)
        top.attributes('-topmost', True)
        self.canvas = tk.Canvas(top, bg=KEY_COLOR, highlightthickness=0, bd=0)
        self.canvas.pack(fill='both', expand=True)
        top.update_idletasks()
        # The native top-level wrapper, not the Tk child, owns transparency.
        self.handle = gui.GetAncestor(top.winfo_id(), 2)
        flags = gui.GetWindowLong(self.handle, wc.GWL_EXSTYLE)
        gui.SetWindowLong(self.handle, wc.GWL_EXSTYLE, flags | wc.WS_EX_LAYERED |
                          wc.WS_EX_TRANSPARENT | wc.WS_EX_TOOLWINDOW | 0x08000000)
        self.rect = None

    def hide(self):
        if self.rect is not None:
            self.top.withdraw()
            self.rect = None

    def draw(self, session, state):
        if (time.perf_counter() - state.timestamp > 0.35 or not state.size
                or not active(session.hwnd, session.pid)):
            self.hide()
            return
        rect = client_rect(session.hwnd)
        x, y, w, h = rect
        if state.size != (w, h):
            self.hide()
            return
        if self.rect != rect:
            self.top.geometry(f'{w}x{h}+0+0')
            self.top.update_idletasks()
            if self.rect is None:
                self.top.deiconify()
            gui.SetWindowPos(self.handle, wc.HWND_TOPMOST, x, y, w, h,
                             wc.SWP_NOACTIVATE | wc.SWP_SHOWWINDOW)
            self.rect = rect
        c = self.canvas
        c.delete('all')
        r = session.radius
        c.create_oval(w/2-r, h/2-r, w/2+r, h/2+r, outline='#aaaaaa')
        for i, (l, t, right, b, score, cls) in enumerate(state.boxes):
            selected = state.target is not None and state.target[0] == i
            color = '#ffcf45' if selected else ('#55caff' if cls == 0 else '#59ef8d')
            c.create_rectangle(l, t, right, b, outline=color, width=2)
            name = 'Friendly' if cls == 0 else 'Avatar'
            c.create_text(l, max(17, t), anchor='sw', text=f'{name} {score:.0%}', fill=color)
        c.create_rectangle(8, 8, 355, 40, fill='#152236', outline='')
        c.create_text(16, 24, anchor='w', text=state.status, fill='white')


class App:
    def __init__(self, root):
        self.root = root
        self.session = None
        self.hud = Hud(root)
        root.title('RIVALS — YOLO aim assist')
        root.minsize(680, 420)
        main = ttk.Frame(root, padding=14)
        main.pack(fill='both', expand=True)
        ttk.Label(main, text='Choose a game window', font=('Segoe UI', 15, 'bold')).pack(anchor='w')
        ttk.Label(main, text='Hold right mouse to aim. Auto-shoot clicks when centered. Release to disengage. F8 stops both.').pack(anchor='w', pady=6)
        self.tree = ttk.Treeview(main, columns=('exe', 'title'), show='headings', selectmode='browse')
        for col, label, width in [('exe', 'Application', 210), ('title', 'Window', 480)]:
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width)
        self.tree.pack(fill='both', expand=True)
        row = ttk.Frame(main)
        row.pack(fill='x', pady=10)
        self.radius = tk.IntVar(value=180)
        self.strength = tk.IntVar(value=25)
        self.show_hud = tk.BooleanVar(value=True)
        for label, var, low, high in [('Radius (px)', self.radius, 10, 1000), ('Strength (%)', self.strength, 1, 100)]:
            ttk.Label(row, text=label).pack(side='left')
            ttk.Spinbox(row, from_=low, to=high, increment=5, width=5, textvariable=var).pack(side='left', padx=(5, 15))
        ttk.Checkbutton(row, text='Show overlay', variable=self.show_hud).pack(side='left')
        self.auto_shoot = tk.BooleanVar(value=False)
        self.auto_btn = ttk.Checkbutton(row, text='Auto-shoot (Roblox)', variable=self.auto_shoot)
        self.auto_btn.pack(side='left', padx=8)
        actions = ttk.Frame(main)
        actions.pack(fill='x')
        ttk.Button(actions, text='Refresh', command=self.refresh).pack(side='left')
        self.start_btn = ttk.Button(actions, text='Start', command=self.start)
        self.start_btn.pack(side='left', padx=8)
        ttk.Button(actions, text='Stop (F8)', command=self.stop).pack(side='left')
        self.status = ttk.Label(main, text='Select a window, then press Start.', wraplength=650)
        self.status.pack(anchor='w', pady=(10, 0))
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh()
        self.tick()

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        self.pids = {}
        for hwnd, title in list_windows():
            try:
                pid = win32process.GetWindowThreadProcessId(hwnd)[1]
                if pid == os.getpid() or gui.GetClientRect(hwnd)[2] < 250:
                    continue
                try:
                    exe = psutil.Process(pid).name()
                except psutil.Error:
                    exe = f'PID {pid}'
                self.pids[hwnd] = pid
                self.tree.insert('', 'end', iid=str(hwnd), values=(exe, title))
            except gui.error:
                continue

    def start(self):
        if self.session:
            return
        selection = self.tree.selection()
        if not selection:
            self.status.config(text='Select the game from the list first.')
            return
        hwnd = int(selection[0])
        if not gui.IsWindow(hwnd) or gui.IsIconic(hwnd):
            self.status.config(text='Restore the window or refresh the list.')
            return
        try:
            radius, strength = self.radius.get(), self.strength.get()
            if not (10 <= radius <= 1000 and 1 <= strength <= 100):
                raise ValueError
        except (tk.TclError, ValueError):
            self.status.config(text='Use radius 10–1000 and strength 1–100.')
            return
        pid = self.pids[hwnd]
        if self.auto_shoot.get():
            try:
                is_roblox = (win32process.GetWindowThreadProcessId(hwnd)[1] == pid and
                             psutil.Process(pid).name().casefold() == 'robloxplayerbeta.exe')
            except (psutil.Error, gui.error):
                is_roblox = False
            if not is_roblox:
                self.status.config(text='Auto-shoot requires RobloxPlayerBeta.exe. Select Roblox or uncheck Auto-shoot.')
                return
        self.session = Session(hwnd, pid, radius, strength/100, self.auto_shoot.get())
        self.auto_btn.config(state='disabled')
        self.start_btn.config(state='disabled')
        self.session.thread.start()

    def stop(self):
        if self.session:
            self.session.stop.set()
            self.hud.hide()

    def tick(self):
        s = self.session
        if s:
            if down(wc.VK_F8):
                self.stop()
            if not s.thread.is_alive():
                self.status.config(text=s.state.status)
                self.hud.hide()
                self.session = None
                self.start_btn.config(state='normal')
                self.auto_btn.config(state='normal')
            elif s.stop.is_set():
                self.status.config(text='Stopping…')
            else:
                state = s.state
                self.status.config(text=state.status)
                try:
                    if self.show_hud.get():
                        self.hud.draw(s, state)
                    else:
                        self.hud.hide()
                except gui.error:
                    self.hud.hide()
        self.root.after(25, self.tick)

    def close(self):
        self.stop()
        self.root.destroy()


if __name__ == '__main__':
    enable_dpi()
    root = tk.Tk()
    App(root)
    root.mainloop()
