import csv
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

PASS, FAIL = 0, 0
CAMDIR = "/tmp/beampilot_test_cam"


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  \033[32mPASS\033[0m  {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  \033[31mFAIL\033[0m  {name}" + (f"  {detail}" if detail else ""))
    return ok


def section(title):
    print(f"\n\033[1m{title}\033[0m")


class FakeBeamNG:
    def __init__(self, port):
        os.makedirs(CAMDIR, exist_ok=True)
        self.car = {"v": 0.0, "steer": 0.0, "x": 100.0}
        self.cmd = {"s": 0.0, "t": 0.0, "b": 0.0}
        self.controlling = False
        self.cams, self.got, self.ai = [], [], None
        self.st = {"enabled": False, "period": 0.1, "persist": True,
                   "pinev": True, "ev": None, "stabilize": True,
                   "near": 0.15, "ext": "jpg"}
        self._run = True
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(1)
        self.srv.settimeout(0.5)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while self._run:
            try:
                c, _ = self.srv.accept()
            except (socket.timeout, OSError):
                continue
            c.settimeout(0.02)
            c.sendall(("H,beampilot,2,%s/\n" % CAMDIR).encode())
            buf, f, slot = b"", 0, {}
            while self._run:
                try:
                    d = c.recv(4096)
                    if not d:
                        break
                    buf += d
                    while b"\n" in buf:
                        ln, buf = buf.split(b"\n", 1)
                        self._handle(ln.decode().strip())
                except socket.timeout:
                    pass
                except OSError:
                    break
                g, b_, s = ((self.cmd["t"], self.cmd["b"], self.cmd["s"])
                            if self.controlling else (0, 0, 0))
                self.car["v"] = max(0.0, min(self.car["v"]
                                             + (g * 4 - b_ * 9 - 0.2) * 0.02, 40))
                self.car["steer"] += (s - self.car["steer"]) * 0.3
                self.car["x"] += self.car["v"] * 0.02
                f += 1
                row = [f, f * 0.02, self.car["steer"], g, b_, 0, 0, 2000.0,
                       self.car["v"], self.car["v"], 3, 0.8,
                       self.car["x"], 200.0, 30.0, self.car["v"], 0.0, 0.0,
                       1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                       1 if self.controlling else 0, f, 1, 0, 1, 0, 1, 0]
                try:
                    c.sendall(("S," + ",".join(str(x) for x in row) + "\n").encode())
                except OSError:
                    break
                if self.st["enabled"] and self.cams and f % 3 == 0:
                    for cam in self.cams:
                        s2 = "B" if slot.get(cam["name"]) == "A" else "A"
                        slot[cam["name"]] = s2
                        p = "cam_%s_%s.%s" % (cam["name"], s2, self.st["ext"])
                        img = np.full((cam["h"], cam["w"], 3), 70, np.uint8)
                        cv2.line(img, (cam["w"] // 2 - 30, 0),
                                 (20, cam["h"]), (255, 255, 255), 3)
                        cv2.imwrite(os.path.join(CAMDIR, p), img)
                        try:
                            c.sendall(("F,%s,%s,%d\n" % (cam["name"], p, f)).encode())
                        except OSError:
                            break
                time.sleep(0.02)
            c.close()

    def _handle(self, ln):
        self.got.append(ln)
        if ln.startswith("C,"):
            p = ln.split(",")
            self.cmd = {"s": float(p[1]), "t": float(p[2]), "b": float(p[3])}
            self.controlling = True
        elif ln == "N":
            self.controlling = False
            self.cmd = {"s": 0.0, "t": 0.0, "b": 0.0}
        elif ln.startswith("A,"):
            self.ai = ln.split(",", 1)[1]
        elif ln == "M,clear":
            self.cams = []
        elif ln.startswith("M,"):
            p = ln.split(",")
            self.cams.append({"name": p[1], "w": int(p[8]), "h": int(p[9])})
        elif ln.startswith("K,"):
            _, k, val = ln.split(",", 2)
            if k in ("persist", "pinev", "stabilize"):
                self.st[k] = val == "1"
            elif k == "ev":
                self.st["ev"] = float(val) if val else None
            elif k in ("near", "period"):
                self.st[k] = float(val) if val else self.st[k]
            elif k == "ext":
                self.st[k] = val
        elif ln.startswith("V,"):
            p = ln.split(",")
            self.st["enabled"] = p[1] == "1"
            if len(p) > 2 and p[2]:
                self.st["period"] = float(p[2])

    def stop(self):
        self._run = False
        try:
            self.srv.close()
        except OSError:
            pass


def road(shift=0, w=320, h=160):
    i = np.full((h, w, 3), 60, np.uint8)
    i[:h // 4] = (110, 90, 70)
    cv2.line(i, (w // 2 - 20 + shift, 0), (int(0.1 * w) + shift, h), (255,) * 3, 3)
    cv2.line(i, (w // 2 + 20 + shift, 0), (int(0.9 * w) + shift, h), (255,) * 3, 3)
    return i


def main():
    import beampilot

    print("=" * 66)
    print("  BeamPilot test suite")
    print("=" * 66)

    section("1. Source integrity")
    lua = os.path.join(ROOT, "mod/beampilot/lua/ge/extensions/beampilot.lua")
    if shutil.which("luac"):
        r = subprocess.run(["luac", "-p", lua], capture_output=True, text=True)
        check("mod Lua compiles", r.returncode == 0, r.stderr.strip()[:60])
    else:
        print("   (luac not installed - skipped: brew install lua)")
    for f in ("src/beampilot.py", "src/train.py"):
        try:
            import ast
            ast.parse(open(os.path.join(ROOT, f)).read())
            check(f"{f} parses", True)
        except SyntaxError as e:
            check(f"{f} parses", False, str(e))
    installed = os.path.expanduser(
        "~/Library/Application Support/CrossOver/Bottles/Steam/drive_c/users/"
        "crossover/AppData/Local/BeamNG/BeamNG.drive/current/mods/unpacked/"
        "beampilot/lua/ge/extensions/beampilot.lua")
    if os.path.exists(installed):
        same = open(installed).read() == open(lua).read()
        check("installed mod matches source", same,
              "" if same else "run ./scripts/install_mod.sh")

    section("2. Mod link")
    port = 4599
    mock = FakeBeamNG(port)
    time.sleep(0.3)
    car = beampilot.Car(port=port)
    for _ in range(60):
        if car.packets > 3:
            break
        time.sleep(0.05)
    check("connects", car.connected)
    check("receives state", car.packets > 3, f"{car.packets} packets")
    check("decodes all fields", len(car.state) == len(beampilot._STATE_FIELDS),
          f"{len(car.state)} fields")
    check("speed decoded", car.speed >= 0)
    check("vehicle electrics flagged ok", car.vehicle_ok)
    check("has_vehicle flagged", car.has_vehicle)
    check("blinker decoded", car.blinker == 1, f"blinker={car.blinker}")
    check("userpath received", bool(car.userpath), car.userpath)

    section("3. Control out")
    for _ in range(40):
        car.drive(0.5, 1.0, 0.0)
        time.sleep(0.02)
    check("throttle moves the car", mock.car["v"] > 2.0,
          f"{mock.car['v']:.1f} m/s")
    check("steering reaches the car", mock.car["steer"] > 0.3,
          f"{mock.car['steer']:+.2f}")
    check("values clamped", all(
        abs(float(g.split(",")[1])) <= 1.0 for g in mock.got if g.startswith("C,")))
    car.let_go()
    time.sleep(0.2)
    check("let_go releases control", not mock.controlling)
    car.set_ai("random")
    time.sleep(0.2)
    check("can hand over to BeamNG's AI", mock.ai == "random")
    car.set_ai("stop")
    time.sleep(0.2)

    section("4. Camera")
    real_port, beampilot.MOD_PORT = beampilot.MOD_PORT, port
    cam = beampilot.ModCamera(car)
    for _ in range(100):
        if cam.ready:
            break
        time.sleep(0.05)
    check("frames arrive", cam.ready, f"{sum(cam.counts.values())} frames")
    f = cam.look()
    r_ = cam.look_raw()
    check("model frame is the right size", f is not None
          and f.shape[:2] == (beampilot.CAM_HEIGHT, beampilot.CAM_WIDTH),
          str(None if f is None else f.shape))
    check("raw frame kept at render size", r_ is not None
          and r_.shape[1] == beampilot.DEFAULT_CAMERA["w"],
          str(None if r_ is None else r_.shape))
    check("persistent view requested", mock.st["persist"] is True)
    check("exposure pinned", mock.st["pinev"] is True)
    check("format is jpg", mock.st["ext"] == "jpg")
    cam.set("period", "0.05")
    time.sleep(0.3)
    check("settings tunable live", mock.st["period"] == 0.05)
    cam.close()
    time.sleep(0.2)
    check("camera off on close", not mock.st["enabled"])

    section("5. Reconnection")
    mock.stop()
    time.sleep(1.5)
    check("notices the mod going away", not car.connected)
    mock2 = FakeBeamNG(port)
    for _ in range(50):
        if car.connected:
            break
        time.sleep(0.1)
    check("reconnects on its own", car.connected)
    cam2 = beampilot.ModCamera(car)
    for _ in range(100):
        if cam2.ready:
            break
        time.sleep(0.05)
    check("camera reconfigures after reconnect", cam2.ready)
    cam2.close()

    section("6. The brain")
    if importlib.util.find_spec("torch") is None:
        print("   (PyTorch not installed - skipped)")
    elif os.path.exists(beampilot.MODEL_PATH):
        brain = beampilot.make_brain()
        st, th, br = brain(road(0))
        check("trained model loads and predicts",
              -1 <= st <= 1 and (th is None or 0 <= th <= 1),
              f"steer {st:+.2f} thr {th} brk {br}")
        check("model predicts pedals" if th is not None
              else "model is steering-only (older checkpoint)", True,
              "3 outputs" if th is not None else "1 output, speed controller used")
        outs = [brain(road(sh))[0] for sh in (-45, 0, 45)]
        check("model responds to lane position", len(set(outs)) == 3,
              " ".join(f"{o:+.2f}" for o in outs))
    else:
        try:
            beampilot.make_brain()
            check("refuses to drive with no model", False, "it did not")
        except SystemExit:
            check("refuses to drive with no model", True,
                  "tells you to record and train")

    section("7. Decide")
    beampilot._memory.update({"steer": 0.0, "target": beampilot.TARGET_SPEED})
    s1 = beampilot.decide(0.0, None, None, 2.0)
    check("single-output model still accelerates", s1[1] > 0.5,
          f"throttle {s1[1]:.2f}")
    beampilot._memory.update({"steer": 0.0, "target": beampilot.TARGET_SPEED})
    s2 = beampilot.decide(0.0, None, None, 18.0)
    check("single-output model still brakes", s2[2] > 0.1, f"brake {s2[2]:.2f}")
    beampilot._memory.update({"steer": 0.0, "target": 5.0, "model_pedals": True})
    sp = 5.0
    for _ in range(30):
        _, t, b = beampilot.decide(0.0, 18.0, None, sp)
        sp += (t * 4 - b * 9 - 0.2) * 0.1
    check("reaches the model's target speed", sp > 10.0, f"{sp:.1f} m/s")

    beampilot._memory.update({"steer": 0.0, "target": 15.0, "model_pedals": True})
    braked = any(beampilot.decide(0.0, 5.0, None, 15.0)[2] > 0.05 for _ in range(20))
    check("brakes for a lower target", braked)

    beampilot._memory.update({"steer": 0.0, "target": beampilot.TARGET_SPEED,
                        "model_pedals": False})
    s3b = beampilot.decide(0.0, 2.0, None, 2.0)
    check("flag ignores the model's target", s3b[1] > 0.5,
          f"holds TARGET_SPEED instead, throttle {s3b[1]:.2f}")

    beampilot._memory.update({"steer": 0.0, "target": 30.0, "model_pedals": True})
    s4 = beampilot.decide(0.0, 40.0, None, beampilot.MAX_SPEED + 5)
    check("speed cap clamps the model's target", s4[1] == 0.0,
          f"throttle {s4[1]:.2f} at {beampilot.MAX_SPEED + 5:.0f} m/s")

    beampilot._memory.update({"steer": 0.0, "model_pedals": True})
    seq = [beampilot.decide(1.0, 12.0, None, 8.0)[0] for _ in range(6)]
    check("steering is rate limited",
          all(abs(b - a) <= beampilot.STEER_SMOOTH + 1e-6 for a, b in zip(seq, seq[1:])),
          " ".join(f"{v:.2f}" for v in seq))

    section("8. Overlay")
    img = beampilot.overlay(road(0, 640, 320), car, fps=20.0, engaged=True)
    check("renders", img is not None and img.shape[:2] == (320, 640))
    check("leaves most of the picture alone",
          float(np.mean(img[:250] != road(0, 640, 320)[:250])) < 0.01)

    section("9. Recording")
    car.close()
    time.sleep(0.4)
    tmp = "/tmp/beampilot_test_rec"
    shutil.rmtree(tmp, ignore_errors=True)
    old_dir, old_hot, old_cam = beampilot.DATA_DIR, beampilot.Hotkeys, beampilot.Camera
    beampilot.DATA_DIR = tmp
    mock2.car["v"] = 12.0
    n = {"i": 0}

    class K:
        engaged = False
        quit = False

        def stop(self):
            pass

    class C(old_cam):
        def look(self, name=None):
            n["i"] += 1
            if n["i"] > 200:
                raise KeyboardInterrupt
            return old_cam.look(self, name)

    beampilot.Hotkeys, beampilot.Camera = K, C
    _imshow, _wait, _destroy = cv2.imshow, cv2.waitKey, cv2.destroyAllWindows
    cv2.imshow = lambda *a: None
    cv2.waitKey = lambda *a: 255
    cv2.destroyAllWindows = lambda: None
    try:
        beampilot.record(auto_ai=True)
    except Exception as e:
        print("   record raised:", e)
    cv2.imshow, cv2.waitKey, cv2.destroyAllWindows = _imshow, _wait, _destroy
    beampilot.DATA_DIR, beampilot.Hotkeys, beampilot.Camera = old_dir, old_hot, old_cam

    ok = os.path.exists(f"{tmp}/log.csv")
    rows = list(csv.DictReader(open(f"{tmp}/log.csv"))) if ok else []
    check("writes a log", bool(rows), f"{len(rows)} rows")
    check("writes frames", ok and len(os.listdir(f"{tmp}/frames")) > 0,
          f"{len(os.listdir(f'{tmp}/frames')) if ok else 0} files")
    if rows:
        need = {"steering", "wheelspeed", "signal_left", "hazard", "throttle"}
        check("log has the columns train.py needs",
              need <= set(rows[0]), f"{len(rows[0])} columns")
    check("starts and stops BeamNG's AI", mock2.ai == "stop", str(mock2.ai))

    mock2.stop()

    section("10. Your recorded dataset")
    D = os.path.expanduser("~/BeamPilot-data")
    if not os.path.exists(f"{D}/log.csv"):
        print("   (none recorded yet - skipped)")
    else:
        rows = list(csv.DictReader(open(f"{D}/log.csv")))
        st_ = np.array([float(r["steering"]) for r in rows])
        sp_ = np.array([abs(float(r["wheelspeed"])) for r in rows])
        use = sp_ >= 2.0
        check("enough usable frames", use.sum() > 5000, f"{use.sum()}")
        turn = (np.abs(st_[use]) > 0.05).mean()
        check("enough cornering", turn > 0.15, f"{100 * turn:.0f}% turning")
        files = sorted(os.listdir(f"{D}/frames"))
        b = np.array([cv2.imread(f"{D}/frames/{files[i]}").mean()
                      for i in range(0, len(files), max(1, len(files) // 60))])
        check("frames are properly exposed", (b < 10).mean() < 0.2,
              f"{100 * (b < 10).mean():.0f}% too dark")
        check("frames vary", float(np.std(b)) > 1.0, f"std {np.std(b):.1f}")

    section("11. Live BeamNG (read-only)")
    beampilot.MOD_PORT = real_port
    probe = beampilot.Car()
    for _ in range(25):
        if probe.packets > 2:
            break
        time.sleep(0.1)
    if not probe.connected:
        print("   (mod not running - skipped)")
    else:
        check("real mod connected", True, f"{probe.packets} packets")
        check("real vehicle data arriving", probe.vehicle_ok,
              f"vupd={int(probe.state.get('vupd', 0))}")
        check("real position looks sane",
              any(abs(v) > 0.01 for v in probe.pos),
              "(%.0f, %.0f, %.0f)" % probe.pos)
    probe._run = False

    print("\n" + "=" * 66)
    print(f"  {PASS} passed, {FAIL} failed")
    print("=" * 66)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
