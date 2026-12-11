import os
import socket
import sys
import threading
import time

import cv2
import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MOD_HOST = "127.0.0.1"
MOD_PORT = 4567


WINDOW_MATCH = "BeamNG"
REGION = None


CROP_TOP = 0.35
CROP_BOTTOM = 0.90

CAM_WIDTH, CAM_HEIGHT = 320, 160


CAMERA_SOURCE = "auto"


CAM_PERIOD = 0.0


CAM_PERSIST = True


CAM_PIN_EXPOSURE = True
CAM_EV = None


CAM_STABILIZE = True


CAM_FORMAT = "jpg"


CAM_NEAR = 0.15


DEFAULT_CAMERA = {"name": "front", "x": 0.0, "y": 2.5, "z": 1.1,
                  "yaw": 0, "pitch": -6, "fov": 75,
                  "w": 800, "h": 400}


CAM_SIZES = [(480, 240), (640, 320), (800, 400), (1024, 512), (1280, 640)]


CAMERAS = [
    DEFAULT_CAMERA,
    {**DEFAULT_CAMERA, "name": "left", "x": -0.9, "yaw": -4},
    {**DEFAULT_CAMERA, "name": "right", "x": 0.9, "yaw": 4},
]

RECOVERY_CORRECTION = 0.18

TARGET_SPEED = 12.0

MAX_SPEED = 22.0

USE_MODEL_PEDALS = True
STEER_SMOOTH = 0.20
SPEED_KP = 0.35
BRAKE_KP = 0.15

STEER_LEAD = 0.10
STEER_DAMP_WINDOW = 0.40

STEER_SPEED_COMP = False
STEER_COMP_REF = 12.0
STEER_COMP_POWER = 2.0

FPS = 30

DATA_DIR = os.path.expanduser("~/BeamPilot-data")
RECORD_FPS = 15

MIN_RECORD_SPEED = 0.0
STOPPED_SECONDS = 6.0

AI_MODE = "traffic"
MODEL_PATH = os.path.join(ROOT, "models", "lanenet.pt")


_STATE_FIELDS = [
    "frame", "time",
    "steering", "throttle", "brake", "clutch", "parkingbrake",
    "rpm", "wheelspeed", "airspeed", "gear", "fuel",
    "px", "py", "pz", "vx", "vy", "vz",
    "dx", "dy", "dz", "ux", "uy", "uz",
    "controlling", "vupd", "hasveh",
    "signal_left", "signal_right", "hazard", "lights", "reverse",
]


class Car:
    def __init__(self, host=None, port=None):
        self.host = host if host is not None else MOD_HOST
        self.port = port if port is not None else MOD_PORT
        self.connected = False
        self.state = {k: 0.0 for k in _STATE_FIELDS}
        self.packets = 0
        self.userpath = ""
        self.on_frame = None
        self.mod_errors = []
        self.generation = 0
        self._opened = time.time()
        self._sock = None
        self._lock = threading.Lock()
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    @property
    def speed(self):
        return abs(self.state.get("wheelspeed", 0.0))

    @property
    def steering(self):
        return self.state.get("steering", 0.0)

    @property
    def stalled(self):
        return (self.connected and self.packets == 0
                and time.time() - self._opened > 3.0)

    @property
    def vehicle_ok(self):
        return self.state.get("vupd", 0) > 0

    @property
    def has_vehicle(self):
        return self.state.get("hasveh", 0) > 0

    @property
    def blinker(self):
        s = self.state
        if s.get("hazard", 0):
            return 0
        return (1 if s.get("signal_right", 0) else 0) -\
               (1 if s.get("signal_left", 0) else 0)

    @property
    def pos(self):
        s = self.state
        return (s.get("px", 0.0), s.get("py", 0.0), s.get("pz", 0.0))

    @property
    def heading(self):
        s = self.state
        return float(np.arctan2(s.get("dy", 0.0), s.get("dx", 1.0)))

    def _loop(self):
        while self._run:
            try:
                s = socket.create_connection((self.host, self.port), timeout=3.0)
                s.settimeout(1.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with self._lock:
                    self._sock = s
                self.generation += 1
                self._opened = time.time()
                self.connected = True
                self._read(s)
            except OSError:
                pass
            finally:
                self.connected = False
                with self._lock:
                    if self._sock:
                        try:
                            self._sock.close()
                        except OSError:
                            pass
                    self._sock = None
            if self._run:
                time.sleep(1.0)

    def _read(self, sock):
        buf = b""
        while self._run:
            try:
                chunk = sock.recv(8192)
            except socket.timeout:
                continue
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._handle(line.decode("utf-8", "replace").strip())

    def _handle(self, line):
        if not line:
            return
        if line[0] == "H":
            bits = line.split(",")
            if len(bits) > 3:
                self.userpath = bits[3]
            print(f"[mod] connected: {line}")
            return
        if line[0] == "F":
            bits = line.split(",")
            if len(bits) >= 4 and self.on_frame:
                try:
                    self.on_frame(bits[1], bits[2], int(bits[3]))
                except Exception as e:
                    self.mod_errors.append(str(e))
            return
        if line[0] == "E":
            self.mod_errors.append(line[2:])
            print(f"[mod] ERROR: {line[2:]}")
            return
        if line[0] != "S":
            return
        parts = line.split(",")[1:]
        if len(parts) < len(_STATE_FIELDS):
            return
        try:
            values = [float(p) for p in parts[:len(_STATE_FIELDS)]]
        except ValueError:
            return
        self.state = dict(zip(_STATE_FIELDS, values))
        self.packets += 1

    def _send(self, line):
        with self._lock:
            if not self._sock:
                return False
            try:
                self._sock.sendall(line.encode())
                return True
            except OSError:
                return False

    def drive(self, steer, throttle, brake):
        return self._send("C,%.4f,%.4f,%.4f\n" % (
            max(-1.0, min(1.0, steer)),
            max(0.0, min(1.0, throttle)),
            max(0.0, min(1.0, brake))))

    def let_go(self):
        return self._send("N\n")

    def send_raw(self, line):
        return self._send(line)

    def set_ai(self, mode):
        return self._send("A,%s\n" % mode)

    def close(self):
        self.let_go()
        time.sleep(0.2)
        self._run = False
        with self._lock:
            if self._sock:
                try:
                    self._sock.close()
                except OSError:
                    pass


def find_beamng_userdir():
    import glob
    pattern = os.path.expanduser(
        "~/Library/Application Support/CrossOver/Bottles/*/drive_c/users/*/"
        "AppData/Local/BeamNG/BeamNG.drive/current")
    hits = glob.glob(pattern)
    return hits[0] if hits else None


class ModCamera:
    def __init__(self, car, cameras=None, period=None):
        self.car = car
        self.cameras = cameras if cameras is not None else CAMERAS
        self.period = period if period is not None else CAM_PERIOD
        self.frames = {}
        self.raw = {}
        self.counts = {}
        self.userdir = find_beamng_userdir()
        self.error = ""

        self._pending = {}
        self._wake = threading.Event()
        self._run = True
        threading.Thread(target=self._decoder, daemon=True).start()

        car.on_frame = self._on_frame
        self._gen = -1
        self.ensure()

    def _decoder(self):
        while self._run:
            self._wake.wait(0.5)
            self._wake.clear()
            while self._pending and self._run:
                name, path = self._pending.popitem()
                real = self._resolve(path)
                if not real:
                    self.error = f"can't find {path}"
                    continue
                img = cv2.imread(real)
                if img is None:
                    continue
                self.raw[name] = img
                self.frames[name] = cv2.resize(
                    img, (CAM_WIDTH, CAM_HEIGHT), interpolation=cv2.INTER_AREA)
                self.counts[name] = self.counts.get(name, 0) + 1

    def ensure(self):
        gen = self.car.generation
        if gen == self._gen or not self.car.connected:
            return
        if self._configure():
            self._gen = gen

    def _configure(self):
        if not self.car.send_raw("M,clear\n"):
            return False
        for c in self.cameras:
            self.car.send_raw("M,%s,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%d,%d\n" % (
                c["name"], c["x"], c["y"], c["z"], c.get("yaw", 0),
                c.get("pitch", 0), c.get("fov", 75), c["w"], c["h"]))
        for k, val in (("persist", "1" if CAM_PERSIST else "0"),
                       ("pinev", "1" if CAM_PIN_EXPOSURE else "0"),
                       ("ev", "" if CAM_EV is None else "%.2f" % CAM_EV),
                       ("stabilize", "1" if CAM_STABILIZE else "0"),
                       ("near", "%.3f" % CAM_NEAR),
                       ("ext", CAM_FORMAT)):
            self.car.send_raw("K,%s,%s\n" % (k, val))
        return bool(self.car.send_raw("V,1,%.3f\n" % self.period))

    def set(self, key, value):
        self.car.send_raw("K,%s,%s\n" % (key, value))

    def set_resolution(self, w, h):
        for c in self.cameras:
            c["w"], c["h"] = w, h
        self.car.send_raw("M,clear\n")
        for c in self.cameras:
            self.car.send_raw("M,%s,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%d,%d\n" % (
                c["name"], c["x"], c["y"], c["z"], c.get("yaw", 0),
                c.get("pitch", 0), c.get("fov", 75), c["w"], c["h"]))

    @staticmethod
    def _to_mac(winpath):
        import glob
        p = winpath.replace("\\", "/")
        if len(p) > 2 and p[1] == ":":
            for root in glob.glob(os.path.expanduser(
                    "~/Library/Application Support/CrossOver/Bottles/*/drive_c")):
                cand = os.path.join(root, p[3:])
                if os.path.exists(cand):
                    return cand
        return p

    def _resolve(self, path):
        path = path.replace("\\", "/")
        if os.path.exists(path):
            return path

        bases = []
        if self.car.userpath:
            bases.append(self._to_mac(self.car.userpath))
        if self.userdir:
            bases.append(self.userdir)

        for base in bases:
            cand = os.path.join(base, path.lstrip("/"))
            if os.path.exists(cand):
                return cand
        return None

    def _on_frame(self, name, path, n):
        self._pending[name] = path
        self._wake.set()

    @property
    def ready(self):
        return bool(self.frames)

    def look(self, name=None):
        name = name or self.cameras[0]["name"]
        return self.frames.get(name)

    def look_raw(self, name=None):
        name = name or self.cameras[0]["name"]
        return self.raw.get(name)

    def close(self):
        self._run = False
        self._wake.set()
        try:
            self.car.send_raw("V,0\n")
        except Exception:
            pass


def find_window(match=None):
    match = match if match is not None else WINDOW_MATCH
    try:
        from Quartz import (CGWindowListCopyWindowInfo,
                            kCGWindowListOptionOnScreenOnly, kCGNullWindowID)
    except ImportError:
        return None

    best = None
    for w in CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly,
                                        kCGNullWindowID) or []:
        owner = str(w.get("kCGWindowOwnerName", ""))
        title = str(w.get("kCGWindowName", ""))
        if match.lower() not in owner.lower() and match.lower() not in title.lower():
            continue
        b = w.get("kCGWindowBounds", {})
        area = b.get("Width", 0) * b.get("Height", 0)
        if area < 100_000:
            continue
        if best is None or area > best[0]:
            best = (area, {"left": int(b["X"]), "top": int(b["Y"]),
                           "width": int(b["Width"]), "height": int(b["Height"])})
    return best[1] if best else None


class Eyes:
    def __init__(self, region=None):
        import mss
        self.sct = mss.mss()
        self.auto = region is None and REGION is None
        self.region = region or REGION or find_window()
        if self.region is None:
            self.region = self.sct.monitors[1]
            print("!! Couldn't find the BeamNG window - capturing the whole "
                  "screen instead. Is BeamNG running?")
        self._checked = 0.0

    def refind(self):
        if not self.auto:
            return
        found = find_window()
        if found and found != self.region:
            print(f"[camera] BeamNG window moved -> {found}")
            self.region = found

    def look(self):
        now = time.time()
        if now - self._checked > 3.0:
            self._checked = now
            self.refind()

        shot = np.asarray(self.sct.grab(self.region))[:, :, :3]
        h = shot.shape[0]
        shot = shot[int(h * CROP_TOP):int(h * CROP_BOTTOM)]
        return cv2.resize(shot, (CAM_WIDTH, CAM_HEIGHT), interpolation=cv2.INTER_AREA)

    def close(self):
        self.sct.close()


class Camera:
    def __init__(self, car, cameras=None):
        self.mod = None
        self.screen = None
        self._started = time.time()

        if CAMERA_SOURCE in ("mod", "auto"):
            try:
                self.mod = ModCamera(car, cameras)
            except Exception as e:
                print(f"!! mod camera failed: {e}")

        if CAMERA_SOURCE == "screen" or (CAMERA_SOURCE == "auto" and not self.mod):
            self._use_screen()

    def _use_screen(self):
        if self.screen is None:
            self.screen = Eyes()
            print(f"[camera] screen capture: {self.screen.region}")

    def look(self, name=None):
        if self.mod:
            self.mod.ensure()
            frame = self.mod.look(name)
            if frame is not None:
                return frame
            if (CAMERA_SOURCE == "auto" and self.screen is None
                    and time.time() - self._started > 5.0):
                print("!! no mod camera frames after 5s - falling back to the screen")
                self._use_screen()
        if self.screen is not None:
            return self.screen.look()
        return None

    def look_raw(self, name=None):
        if self.mod:
            frame = self.mod.look_raw(name)
            if frame is not None:
                return frame
        return self.look(name)

    def frame_count(self, name=None):
        if self.mod:
            name = name or self.mod.cameras[0]["name"]
            n = self.mod.counts.get(name)
            if n is not None:
                return n
        self._grabs = getattr(self, "_grabs", 0) + 1
        return self._grabs

    def close(self):
        if self.mod:
            self.mod.close()
        if self.screen:
            self.screen.close()


_memory = {"steer": 0.0, "target": TARGET_SPEED,
           "model_pedals": USE_MODEL_PEDALS,
           "damp": STEER_LEAD, "speed_comp": STEER_SPEED_COMP,
           "want_hist": [], "want": 0.0}


class NeuralNet:
    def __init__(self, path=MODEL_PATH):
        import torch
        self.torch = torch
        self.model = torch.jit.load(path, map_location="cpu").eval()

        self.takes_speed = True
        with torch.no_grad():
            try:
                self.model(torch.zeros(1, 3, CAM_HEIGHT, CAM_WIDTH),
                           torch.zeros(1))
            except Exception:
                self.takes_speed = False
        print(f"Using trained model: {path}"
              f"  ({'speed-aware' if self.takes_speed else 'image only'})")

    def __call__(self, frame, speed=0.0):
        torch = self.torch
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            if self.takes_speed:
                out = self.model(x, torch.tensor([float(speed)])).squeeze().tolist()
            else:
                out = self.model(x).squeeze().tolist()
        if isinstance(out, float):
            out = [out]
        steer = float(np.clip(out[0], -1, 1))
        if len(out) == 2:
            return steer, float(np.clip(out[1], 0, MAX_SPEED)), None
        if len(out) == 3:
            return steer, None, (float(np.clip(out[1], 0, 1)),
                                 float(np.clip(out[2], 0, 1)))
        return steer, None, None


def make_brain():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(
            f"No model at {MODEL_PATH}.\n"
            "Record some driving and train one first:\n"
            "    python3 src/beampilot.py record ai\n"
            "    python3 src/train.py")
    return NeuralNet()


TRACE_PATH = os.path.join(ROOT, "logs", "drive_trace.csv")


def save_trace(trace):
    if len(trace) < 30:
        return
    try:
        import csv as _csv
        os.makedirs(os.path.dirname(TRACE_PATH), exist_ok=True)
        with open(TRACE_PATH, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["t", "fresh", "cam_fps", "model", "target",
                        "steer", "speed", "engaged"])
            w.writerows(("%.4f" % r[0], r[1], "%.1f" % r[2], "%.5f" % r[3],
                         "%.5f" % r[4], "%.5f" % r[5], "%.3f" % r[6], r[7])
                        for r in trace)
        print(f"wrote {TRACE_PATH} ({len(trace)} ticks)")
    except Exception as e:
        print(f"could not write trace: {e}")


def decide(want_steer, want_speed, legacy_pedals, speed, fresh=True):
    if fresh:
        want = float(np.clip(want_steer, -1, 1))

        if _memory["speed_comp"]:
            want *= min(1.0,
                        (STEER_COMP_REF / max(speed, 1.0)) ** STEER_COMP_POWER)

        now = time.perf_counter()
        hist = _memory["want_hist"]
        hist.append((now, want))
        while len(hist) > 2 and now - hist[0][0] > STEER_DAMP_WINDOW:
            hist.pop(0)
        if _memory["damp"] and len(hist) > 1:
            span = now - hist[0][0]
            if span > 1e-3:
                want += _memory["damp"] * (want - hist[0][1]) / span

        _memory["want"] = float(np.clip(want, -1, 1))

    want = _memory["want"]
    change = np.clip(want - _memory["steer"], -STEER_SMOOTH, STEER_SMOOTH)
    steer = _memory["steer"] + change
    _memory["steer"] = steer

    use_model = _memory.get("model_pedals", USE_MODEL_PEDALS)

    if use_model and legacy_pedals is not None:
        throttle, brake = legacy_pedals
    else:
        if use_model and want_speed is not None:
            want_target = min(want_speed, MAX_SPEED)
        else:
            want_target = TARGET_SPEED * (1 - 0.25 * min(1, abs(steer)))

        _memory["target"] = min(MAX_SPEED,
                                0.9 * _memory["target"] + 0.1 * want_target)
        error = _memory["target"] - speed
        throttle = min(1.0, SPEED_KP * error) if error > 0 else 0.0
        brake = min(1.0, BRAKE_KP * (-error - 2.0)) if error < -2.0 else 0.0

    if speed > MAX_SPEED:
        throttle = 0.0
        brake = max(brake, min(1.0, 0.2 * (speed - MAX_SPEED)))

    return float(np.clip(steer, -1, 1)), float(np.clip(throttle, 0, 1)), \
        float(np.clip(brake, 0, 1))


def tile(cams, frames):
    order = {"left": 0, "front": 1, "right": 2}
    named = [(c["name"], frames.get(c["name"])) for c in cams]
    named = [(n, f) for n, f in named if f is not None]
    named.sort(key=lambda nf: (order.get(nf[0], 9), nf[0]))
    if not named:
        return None
    out = []
    for name, f in named:
        f = f.copy()
        cv2.rectangle(f, (0, 0), (len(name) * 11 + 10, 20), (0, 0, 0), -1)
        cv2.putText(f, name, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        out.append(f)
    return np.hstack(out) if len(out) > 1 else out[0]


def overlay(img, car, fps=0.0, engaged=None):
    img = img.copy()
    h, w = img.shape[:2]
    bar_h = 22

    img[h - bar_h:h] = (img[h - bar_h:h] * 0.25).astype(np.uint8)

    s = car.state
    steer, thr, brk = car.steering, s.get("throttle", 0), s.get("brake", 0)
    y = h - 7
    fnt = cv2.FONT_HERSHEY_SIMPLEX
    W, GY, AM = (255, 255, 255), (150, 150, 150), (0, 200, 255)

    def put(x, text, col=W, sc=0.4):
        cv2.putText(img, text, (x, y), fnt, sc, col, 1, cv2.LINE_AA)
        return x + int(len(text) * sc * 17)

    gear = int(s.get("gear", 0))
    gtxt = "R" if s.get("reverse", 0) else ("N" if gear == 0 else "D%d" % gear)
    x = put(6, "%.0f km/h" % (car.speed * 3.6))
    x = put(x + 4, gtxt, GY)

    blink, haz = car.blinker, s.get("hazard", 0)
    x = put(x + 6, "<", AM if (blink < 0 or haz) else (60, 60, 60), 0.45)
    x = put(x - 2, ">", AM if (blink > 0 or haz) else (60, 60, 60), 0.45)
    if haz:
        x = put(x + 2, "HAZ", (0, 140, 255), 0.35)
    elif s.get("lights", 0):
        x = put(x + 2, "L", (200, 200, 120), 0.35)

    cx = w // 2
    cv2.line(img, (cx, y - 9), (cx, y - 1), (110, 110, 110), 1)
    cv2.line(img, (cx, y - 5), (int(cx + steer * (w * 0.18)), y - 5), AM, 3)
    put(cx + int(w * 0.19), "%+.2f" % steer, AM, 0.38)

    px = w - 150
    for i, (val, col) in enumerate(((thr, (0, 220, 0)), (brk, (0, 0, 230)))):
        top = y - 10 + i * 6
        cv2.rectangle(img, (px, top), (px + 34, top + 4), (70, 70, 70), 1)
        if val > 0.01:
            cv2.rectangle(img, (px, top), (px + int(34 * val), top + 4), col, -1)

    put(w - 100, "%.0f fps" % fps, GY, 0.38)
    if engaged is not None:
        put(w - 42, "AI" if engaged else "man",
            (0, 255, 0) if engaged else (0, 165, 255), 0.38)
    return img


class Hotkeys:
    def __init__(self):
        self.engaged = False
        self.quit = False
        self._listener = None
        try:
            from pynput import keyboard
            self._listener = keyboard.Listener(on_press=self._pressed)
            self._listener.start()
        except Exception as e:
            print(f"!! No global hotkeys ({e}) - press Q in the preview window.")

    def _pressed(self, key):
        from pynput import keyboard
        if key == keyboard.Key.f8:
            self.engaged = not self.engaged
            print("ENGAGED" if self.engaged else "disengaged")
        elif key == keyboard.Key.f9:
            self.quit = True

    def stop(self):
        if self._listener:
            self._listener.stop()


def drive():
    car = Car()
    keys = Hotkeys()
    brain = make_brain()

    print("Waiting for the mod...", end=" ", flush=True)
    for _ in range(50):
        if car.connected:
            break
        time.sleep(0.1)
    print("connected" if car.connected else "NOT CONNECTED (is the mod loaded?)")
    cam = Camera(car, [DEFAULT_CAMERA])
    print("\nF8 = engage/disengage    F9 = quit")
    print("t  = switch pedals between the model and the speed controller\n")

    was = False
    fps = 0.0
    period = 1.0 / FPS
    last_count = None
    have = False
    want = want_speed = legacy = None
    cam_fps = 0.0
    last_fresh = None
    trace = []
    t_start = time.perf_counter()
    try:
        while not keys.quit:
            t0 = time.perf_counter()

            frame = cam.look()
            if frame is None:
                time.sleep(0.02)
                continue

            count = cam.frame_count()
            fresh = count != last_count
            last_count = count
            if fresh:
                if last_fresh is not None:
                    cam_fps = (0.9 * cam_fps
                               + 0.1 / max(t0 - last_fresh, 1e-6))
                last_fresh = t0
            if fresh or not have:
                want, want_speed, legacy = brain(frame, car.speed)
                have = True
            steer, throttle, brake = decide(want, want_speed, legacy,
                                            car.speed, fresh=fresh)

            if keys.engaged and car.connected:
                if not was:
                    _memory["steer"] = 0.0
                    _memory["want_hist"] = []
                    _memory["target"] = max(car.speed, TARGET_SPEED * 0.5)
                car.drive(steer, throttle, brake)
            else:
                steer = throttle = brake = 0.0
                if was:
                    car.let_go()
            was = keys.engaged and car.connected

            view = cam.look_raw()
            if view is not None:
                cv2.imshow("BeamPilot", overlay(view, car, fps, engaged=was))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("t"):
                _memory["model_pedals"] = not _memory["model_pedals"]
                _memory["target"] = max(car.speed, TARGET_SPEED * 0.5)
                print("pedals: %s" % ("model" if _memory["model_pedals"]
                                      else "speed controller"))
            if key in (ord("["), ord("]")):
                _memory["damp"] = max(0.0, round(_memory["damp"]
                                      + (0.05 if key == ord("]") else -0.05), 2))
                print("steer lead: %.2fs%s" % (
                    _memory["damp"],
                    "  (off - expect ping-pong)" if not _memory["damp"] else ""))
            if key == ord("y"):
                _memory["speed_comp"] = not _memory["speed_comp"]
                print("speed compensation: %s"
                      % ("on" if _memory["speed_comp"] else "off"))

            trace.append((t0 - t_start, 1 if fresh else 0, cam_fps,
                          float(want) if want is not None else 0.0,
                          _memory["want"], steer, car.speed,
                          1 if was else 0))

            spent = time.perf_counter() - t0
            fps = 0.9 * fps + 0.1 / max(spent, 1e-6)
            if spent < period:
                time.sleep(period - spent)
    except KeyboardInterrupt:
        pass
    finally:
        save_trace(trace)
        print("releasing control")
        car.close()
        keys.stop()
        cam.close()
        cv2.destroyAllWindows()


def record(auto_ai=False):
    import csv
    import queue

    os.makedirs(f"{DATA_DIR}/frames", exist_ok=True)
    log_path = f"{DATA_DIR}/log.csv"
    is_new = not os.path.exists(log_path)

    car = Car()
    keys = Hotkeys()
    cam = Camera(car)

    work = queue.Queue(maxsize=256)

    def writer():
        while True:
            item = work.get()
            if item is None:
                break
            path, img = item
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    threading.Thread(target=writer, daemon=True).start()

    log = open(log_path, "a", newline="")
    out = csv.writer(log)
    if is_new:
        out.writerow(["frame", "t", "cam", "steer_label"] + _STATE_FIELDS[2:])

    n = len(os.listdir(f"{DATA_DIR}/frames"))
    kept = skipped = 0
    stopped_since = None
    period = 1.0 / RECORD_FPS
    start = time.time()

    print(f"RECORDING to {DATA_DIR}  (already had {n} frames)")
    if auto_ai:
        for _ in range(50):
            if car.connected:
                break
            time.sleep(0.1)
        car.set_ai(AI_MODE)
        print("BeamNG's AI is now driving. Leave this running. F9 to stop.\n")
    else:
        print("Start BeamNG's AI driving, then leave this running. F9 to stop.")
        print("(or run:  python3 src/beampilot.py record ai   to start it for you)\n")

    try:
        while not keys.quit:
            t0 = time.perf_counter()
            frames = {}
            for c in (cam.mod.cameras if cam.mod else [{"name": "front"}]):
                f = cam.look(c["name"])
                if f is not None:
                    frames[c["name"]] = f
            if not frames:
                time.sleep(0.02)
                continue
            s = car.state

            if car.speed > 0.5:
                stopped_since = None
            elif stopped_since is None:
                stopped_since = time.time()
            resting_too_long = (stopped_since is not None
                                and time.time() - stopped_since > STOPPED_SECONDS)

            if car.connected and car.speed >= MIN_RECORD_SPEED and not resting_too_long:
                full = False
                for name, img in frames.items():
                    corr = {"left": RECOVERY_CORRECTION,
                            "right": -RECOVERY_CORRECTION}.get(name, 0.0)
                    label = max(-1.0, min(1.0, car.steering + corr))
                    path = f"{DATA_DIR}/frames/{n:07d}.jpg"
                    try:
                        work.put_nowait((path, img))
                    except queue.Full:
                        skipped += 1
                        full = True
                        break
                    out.writerow([f"{n:07d}", round(time.time() - start, 3),
                                  name, round(label, 5)]
                                 + [round(s.get(k, 0.0), 5)
                                    for k in _STATE_FIELDS[2:]])
                    n += 1
                    kept += 1
                if full:
                    continue
                if kept % 200 == 0:
                    log.flush()

            mins = (time.time() - start) / 60
            saving = car.connected and not resting_too_long
            cams = cam.mod.cameras if cam.mod else [{"name": "front"}]
            view = tile(cams, {c["name"]: cam.look_raw(c["name"]) for c in cams})
            if view is not None:
                img = overlay(view, car, kept / max(time.time() - start, 1e-6))
                label = (f"REC {kept} frames  {mins:.1f} min" if saving
                         else ("paused - too slow" if car.connected
                               else "MOD NOT CONNECTED"))
                cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 255) if saving else (0, 165, 255), 1,
                            cv2.LINE_AA)
                cv2.imshow("BeamPilot - RECORDING", img)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

            spent = time.perf_counter() - t0
            if spent < period:
                time.sleep(period - spent)
    except KeyboardInterrupt:
        pass
    finally:
        if auto_ai:
            car.set_ai("stop")
        print(f"\nsaved {kept} frames to {DATA_DIR}  ({skipped} dropped)")
        work.put(None)
        time.sleep(0.3)
        log.flush()
        log.close()
        car.close()
        keys.stop()
        cam.close()
        cv2.destroyAllWindows()
        print("Now run:  python3 src/train.py")


BOLD, DIM, OFF = "\033[1m", "\033[2m", "\033[0m"
RED, GRN, YEL, CYA, GRY = ("\033[31m", "\033[32m", "\033[33m",
                           "\033[36m", "\033[90m")


class RawKeys:
    def __init__(self):
        self.ok = False
        try:
            import termios
            import tty
            self.termios = termios
            self.fd = sys.stdin.fileno()
            self.saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            self.ok = True
        except Exception:
            pass

    def get(self):
        if not self.ok:
            return None
        import select
        r, _, _ = select.select([sys.stdin], [], [], 0)
        return sys.stdin.read(1) if r else None

    def restore(self):
        if self.ok:
            self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.saved)


def _bar(value, lo=-1.0, hi=1.0, width=22, colour=CYA):
    span = hi - lo
    frac = 0.0 if span == 0 else (value - lo) / span
    frac = max(0.0, min(1.0, frac))
    n = int(frac * width)
    if lo < 0:
        mid = width // 2
        cells = [" "] * width
        cells[mid] = "|"
        end = int(frac * width)
        for k in range(min(mid, end), max(mid, end)):
            cells[k] = "="
        return colour + "".join(cells) + OFF
    return colour + "=" * n + OFF + " " * (width - n)


def _dot(ok, warn=False):
    return (YEL + "●" + OFF) if warn else\
           ((GRN + "●" + OFF) if ok else (RED + "●" + OFF))


class ControlTest:
    def __init__(self, car):
        self.car = car
        self.name = ""
        self.until = 0.0
        self.cmd = (0.0, 0.0, 0.0)
        self.before = None
        self.result = ""
        self.queue = []

    def start(self, name, steer, throttle, brake, seconds):
        self.name = name
        self.cmd = (steer, throttle, brake)
        self.until = time.time() + seconds
        self.before = {"speed": self.car.speed, "steering": self.car.steering}
        self.result = ""

    def auto(self):
        self.queue = [
            ("brake to a stop", 0.0, 0.0, 1.0, 3.0),
            ("THROTTLE", 0.0, 1.0, 0.0, 4.0),
            ("STEER LEFT", -1.0, 0.3, 0.0, 2.5),
            ("STEER RIGHT", 1.0, 0.3, 0.0, 2.5),
            ("BRAKE", 0.0, 0.0, 1.0, 3.0),
        ]

    @property
    def running(self):
        return time.time() < self.until

    def tick(self):
        if self.running:
            self.car.drive(*self.cmd)
            return
        if self.name:
            after_speed = self.car.speed
            after_steer = self.car.steering
            d_speed = after_speed - self.before["speed"]
            d_steer = after_steer - self.before["steering"]
            if "THROTTLE" in self.name:
                self.result = (f"{GRN}car accelerated {d_speed * 3.6:+.0f} km/h{OFF}"
                               if d_speed > 1.0 else
                               f"{RED}no response - car did not move{OFF}")
            elif "BRAKE" in self.name:
                self.result = (f"{GRN}car slowed {d_speed * 3.6:+.0f} km/h{OFF}"
                               if d_speed < -0.5 else
                               f"{YEL}no slowdown (already stopped?){OFF}")
            elif "STEER" in self.name:
                self.result = (f"{GRN}wheel moved {d_steer:+.2f}{OFF}"
                               if abs(d_steer) > 0.05 else
                               f"{RED}wheel did not move{OFF}")
            else:
                self.result = f"{GRY}done{OFF}"
            self.name = ""
            self.car.let_go()
        if self.queue:
            self.start(*self.queue.pop(0))


def monitor():
    car = Car()
    cam = None
    eyes = None
    keys = RawKeys()
    test = ControlTest(car)
    show_preview = False
    want_cam = False
    tune = {"persist": CAM_PERSIST, "pinev": CAM_PIN_EXPOSURE,
            "stabilize": CAM_STABILIZE, "near": CAM_NEAR, "ext": CAM_FORMAT,
            "size": next((i for i, wh in enumerate(CAM_SIZES)
                          if wh == (DEFAULT_CAMERA["w"], DEFAULT_CAMERA["h"])), 2),
            "ev": CAM_EV if CAM_EV is not None else 10.0}
    log_lines = []
    started = time.time()
    last_pkts = 0
    last_rate_at = time.time()
    rate = 0.0
    cam_last = 0
    cam_rate = 0.0
    cam_rate_at = time.time()
    was_connected = None
    cam_asked_at = 0.0
    last_draw = 0.0
    DRAW_EVERY = 0.1
    TICK = 1.0 / 60

    def note(msg):
        log_lines.append(f"{time.strftime('%H:%M:%S')}  {msg}")
        del log_lines[:-4]

    note("connecting to the mod...")
    try:
        while True:
            now = time.time()
            s = car.state

            if now - last_rate_at >= 0.35:
                rate = (car.packets - last_pkts) / (now - last_rate_at)
                last_pkts, last_rate_at = car.packets, now
                if cam:
                    total = sum(cam.counts.values())
                    cam_rate = (total - cam_last) / (now - cam_rate_at)
                    cam_last, cam_rate_at = total, now

            if car.connected != was_connected:
                was_connected = car.connected
                note("connected to the mod" if car.connected
                     else "lost the mod - retrying every second")

            test.tick()

            if want_cam and car.connected and cam is None:
                try:
                    cam = ModCamera(car, CAMERAS, CAM_PERIOD)
                    cam_asked_at = now
                    show_preview = True
                    note(f"mod cameras on ({len(CAMERAS)}) -> "
                         f"{cam.userdir or car.userpath or '?'}")
                except Exception as e:
                    note(f"camera setup failed: {e}")
                    want_cam = False
            if cam:
                cam.ensure()

            redraw = now - last_draw >= DRAW_EVERY
            if redraw:
                last_draw = now
            out = ["\033[H\033[J"]
            out.append(f"{BOLD}  BeamPilot live monitor{OFF}"
                       f"{GRY}          up {now - started:5.0f}s"
                       f"          [q] quit{OFF}\n")
            out.append(GRY + "  " + "-" * 68 + OFF)

            out.append(f"  {_dot(car.connected and not car.stalled)} MOD LINK      "
                       + (f"{RED}connected but silent{OFF} - is another BeamPilot "
                          f"running? the mod takes one client"
                          if car.stalled else
                          f"connected {MOD_HOST}:{MOD_PORT}   {rate:5.1f} msg/s"
                          if car.connected else
                          f"{RED}not connected{OFF} - load the mod: "
                          f"extensions.load('beampilot')"))
            if not car.has_vehicle and car.packets:
                out.append(f"  {_dot(False, warn=True)} VEHICLE DATA  "
                           f"{YEL}no car in the world{OFF} - spawn one / leave "
                           f"the menu")
            else:
                out.append(f"  {_dot(car.vehicle_ok)} VEHICLE DATA  "
                           + (f"ok, {int(s.get('vupd', 0))} updates"
                              if car.vehicle_ok else
                              f"{RED}none{OFF} - steering/speed will read 0. "
                              f"try extensions.reload('beampilot')"))
            if cam:
                if cam.ready:
                    out.append(f"  {_dot(True)} CAMERA (mod)  "
                               f"{len(cam.cameras)} cam(s), {cam_rate:4.1f} fps, "
                               f"{sum(cam.counts.values())} frames"
                               + (f"   {DIM}[p] preview{OFF}"
                                  if not show_preview else ""))
                else:
                    waited = now - cam_asked_at
                    why = (f"{RED}{cam.error}{OFF}" if cam.error else
                           (f"{RED}no frames after {waited:.0f}s{OFF} - see the "
                            f"mod errors below" if waited > 6 else
                            f"{YEL}waiting for the first render...{OFF}"))
                    out.append(f"  {_dot(False, warn=waited <= 6)} CAMERA (mod)  "
                               f"{why}")
            elif eyes:
                out.append(f"  {_dot(True)} CAMERA (screen) {eyes.region}")
            else:
                out.append(f"  {_dot(False, warn=True)} CAMERA        "
                           f"{GRY}off - [c] mod cameras  [v] screen capture{OFF}")

            out.append(GRY + "  " + "-" * 68 + OFF)
            out.append(f"  {BOLD}WHAT THE CAR IS DOING{OFF}   "
                       f"{GRY}(read back from the game){OFF}")
            out.append(f"    steering  {car.steering:+6.3f}  [{_bar(car.steering)}]")
            out.append(f"    throttle  {s.get('throttle', 0):6.3f}  "
                       f"[{_bar(s.get('throttle', 0), 0, 1, colour=GRN)}]")
            out.append(f"    brake     {s.get('brake', 0):6.3f}  "
                       f"[{_bar(s.get('brake', 0), 0, 1, colour=RED)}]")

            out.append(GRY + "  " + "-" * 68 + OFF)
            out.append(f"  {BOLD}MOTION{OFF}")
            out.append(f"    speed     {car.speed * 3.6:6.1f} km/h "
                       f"{GRY}({car.speed:5.2f} m/s){OFF}    "
                       f"rpm {s.get('rpm', 0):6.0f}   gear {int(s.get('gear', 0)):2d}")
            out.append(f"    position  ({s.get('px', 0):9.1f},{s.get('py', 0):9.1f},"
                       f"{s.get('pz', 0):7.1f})")
            out.append(f"    velocity  ({s.get('vx', 0):6.2f},{s.get('vy', 0):6.2f},"
                       f"{s.get('vz', 0):6.2f})   heading "
                       f"{np.degrees(car.heading) % 360:5.1f}°")

            out.append(GRY + "  " + "-" * 68 + OFF)
            ctrl = (f"{GRN}PYTHON IS DRIVING{OFF}" if s.get("controlling", 0)
                    else f"{GRY}game has control{OFF}")
            out.append(f"  {BOLD}PYTHON -> BEAMNG{OFF}   {ctrl}")
            out.append(f"    {DIM}[w]{OFF} throttle  {DIM}[b]{OFF} brake  "
                       f"{DIM}[a]/[d]{OFF} steer  {DIM}[x]{OFF} release  "
                       f"{DIM}[f]{OFF} full test  {DIM}[g]{OFF} game AI "
                       + ("on" if tune.get("ai") else "off"))
            if test.running:
                left = test.until - now
                out.append(f"    {YEL}> {test.name}{OFF}  "
                           f"sending steer={test.cmd[0]:+.2f} "
                           f"thr={test.cmd[1]:.2f} brk={test.cmd[2]:.2f}   "
                           f"{left:.1f}s")
            elif test.result:
                out.append(f"    > {test.result}")
            else:
                out.append(f"    {GRY}> idle{OFF}")

            if cam:
                out.append(GRY + "  " + "-" * 68 + OFF)
                out.append(f"  {BOLD}CAMERA TUNING{OFF}   "
                           f"{GRY}change these while watching the game{OFF}")
                out.append(
                    f"    {DIM}[1]{OFF} view "
                    + (f"{GRN}persistent{OFF}" if tune["persist"]
                       else f"{YEL}cycled{OFF}")
                    + f"    {DIM}[2]{OFF} exposure "
                    + (f"{GRN}pinned EV {tune['ev']:.0f}{OFF}" if tune["pinev"]
                       else f"{YEL}auto (dims the game){OFF}")
                    + f"    {DIM}[3]{OFF} horizon "
                    + (f"{GRN}level{OFF}" if tune["stabilize"]
                       else f"{YEL}body{OFF}"))
                w0, h0 = CAM_SIZES[tune["size"]]
                out.append(f"    {DIM}[4]/[5]{OFF} near clip  "
                           f"{DIM}[6]/[7]{OFF} capture rate  "
                           f"{DIM}[8]{OFF} {tune['ext']}  "
                           f"{DIM}[9]{OFF} {w0}x{h0}  "
                           f"{DIM}[,]/[.]{OFF} brightness")

            out.append(GRY + "  " + "-" * 68 + OFF)
            for ln in log_lines:
                out.append(f"  {GRY}{ln}{OFF}")
            for e in car.mod_errors[-2:]:
                out.append(f"  {RED}mod error: {e}{OFF}")

            if redraw:
                sys.stdout.write("\n".join(out) + "\n")
                sys.stdout.flush()

            if show_preview:
                img = None
                if cam and cam.ready:
                    img = tile(cam.cameras,
                               {c["name"]: cam.look_raw(c["name"])
                                for c in cam.cameras})
                elif eyes:
                    img = eyes.look()
                if img is not None:
                    if img.shape[1] < 640:
                        img = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2))
                    cv2.imshow("BeamPilot camera",
                               overlay(img, car, cam_rate if cam else 0.0))
                    cv2.waitKey(1)

            k = keys.get()
            if k:
                if k == "q":
                    break
                elif k == "w":
                    test.start("THROTTLE", 0, 1.0, 0, 3.0); note("throttle test")
                elif k == "b":
                    test.start("BRAKE", 0, 0, 1.0, 3.0); note("brake test")
                elif k == "a":
                    test.start("STEER LEFT", -1.0, 0.3, 0, 2.5); note("steer left")
                elif k == "d":
                    test.start("STEER RIGHT", 1.0, 0.3, 0, 2.5); note("steer right")
                elif k == "x":
                    test.queue.clear(); test.until = 0; test.name = ""
                    car.let_go(); note("released control")
                elif k == "f":
                    test.auto(); note("full control test - watch the car")
                elif k == "c":
                    want_cam = not want_cam
                    if not want_cam:
                        if cam:
                            cam.close()
                        cam = None
                        note("mod cameras off")
                    elif not car.connected:
                        note("cameras requested - will start once connected")
                elif k == "v":
                    if eyes is None:
                        try:
                            eyes = Eyes(); show_preview = True
                            note(f"screen capture on: {eyes.region}")
                        except Exception as e:
                            note(f"screen capture failed: {e}")
                    else:
                        eyes.close(); eyes = None; note("screen capture off")
                elif k in "123456789" and cam:
                    if k == "1":
                        tune["persist"] = not tune["persist"]
                        cam.set("persist", "1" if tune["persist"] else "0")
                        note(f"view = {'persistent' if tune['persist'] else 'cycled'}")
                    elif k == "2":
                        tune["pinev"] = not tune["pinev"]
                        cam.set("pinev", "1" if tune["pinev"] else "0")
                        note(f"exposure = {'pinned' if tune['pinev'] else 'auto'}")
                    elif k == "3":
                        tune["stabilize"] = not tune["stabilize"]
                        cam.set("stabilize", "1" if tune["stabilize"] else "0")
                        note(f"horizon = {'level' if tune['stabilize'] else 'body'}")
                    elif k in "45":
                        tune["near"] = max(0.02, tune.get("near", CAM_NEAR)
                                           + (0.05 if k == "5" else -0.05))
                        cam.set("near", "%.3f" % tune["near"])
                        note(f"near clip = {tune['near']:.2f}")
                    elif k in "67":
                        step = 0.02 if cam.period <= 0.1 else 0.05
                        cam.period = max(0.0, min(0.5, cam.period
                                                  + (step if k == "6" else -step)))
                        cam.set("period", "%.3f" % cam.period)
                        note(f"capture every {cam.period:.2f}s"
                             + ("  (every frame)" if cam.period <= 0 else
                                "  (~%.0f fps)" % (1 / cam.period)))
                    elif k == "9":
                        tune["size"] = (tune["size"] + 1) % len(CAM_SIZES)
                        w0, h0 = CAM_SIZES[tune["size"]]
                        cam.set_resolution(w0, h0)
                        note(f"render size {w0}x{h0} - watch the fps")
                    elif k == "8":
                        tune["ext"] = "jpg" if tune["ext"] == "png" else "png"
                        cam.set("ext", tune["ext"])
                        note(f"format = {tune['ext']} - watch the fps, and check "
                             f"frames still arrive")
                elif k in ",." and cam:
                    tune["ev"] = max(-20.0, min(20.0, tune["ev"]
                                                + (0.5 if k == "." else -0.5)))
                    if not tune["pinev"]:
                        tune["pinev"] = True
                        cam.set("pinev", "1")
                    cam.set("ev", "%.2f" % tune["ev"])
                    note(f"camera EV {tune['ev']:.1f}"
                         f"  (higher = brighter picture)")
                elif k == "g":
                    tune["ai"] = not tune.get("ai", False)
                    car.set_ai(AI_MODE if tune["ai"] else "stop")
                    note("BeamNG AI driving" if tune["ai"]
                         else "BeamNG AI stopped")
                elif k == "p":
                    show_preview = not show_preview
                    if not show_preview:
                        cv2.destroyAllWindows()
                    note(f"preview {'on' if show_preview else 'off'}")

            time.sleep(TICK)
    except KeyboardInterrupt:
        pass
    finally:
        keys.restore()
        if cam:
            cam.close()
        if eyes:
            eyes.close()
        car.close()
        cv2.destroyAllWindows()
        print("\nreleased control, disconnected.")


if __name__ == "__main__":
    mode = sys.argv[1].lstrip("-") if len(sys.argv) > 1 else "drive"
    if mode in ("test", "t", "monitor", "m"):
        monitor()
    elif mode in ("record", "r"):
        record(auto_ai=(len(sys.argv) > 2 and sys.argv[2].lstrip("-") == "ai"))
    elif mode == "drive":
        drive()
    else:
        print(f"Unknown mode: {mode}\n"
              "Usage:  python3 src/beampilot.py [test | record | drive]")
