# BeamPilot

**A camera-only, end-to-end self-driving stack.**

BeamPilot drives a car from camera pixels. A multi-camera rig feeds a neural driving policy, the policy's commands pass through a control layer and a safety supervisor, and the result reaches the vehicle as analog steering, throttle and brake, 30 times a second. It learned to drive by imitating BeamNG's built-in AI, and a data engine takes it from those demonstrations to a deployed model.

The stack talks to the car through a small vehicle interface. Its reference platform is **BeamNG.drive**, a soft-body physics simulator, where BeamPilot is developed and validated.

https://github.com/user-attachments/assets/fa3d3677-dcf6-4723-87cb-14cc35fa6474

<sub>BeamPilot engaged on a winding mountain road (34 s). Top left is the system's own front camera with its live status bar: speed, steering command, pedals, frame rate and the <code>AI</code> engagement flag.</sub>

> [!IMPORTANT]
> **The policy in this demo was trained on only 30 minutes of driving data.** That's the low end of the [data-collection table](#collection). It shows how far a small amount of data goes, but more data and more varied roads will make the policy much more robust.

---

## The stack

| Layer | What BeamPilot does |
|---|---|
| **Sensors** | A three-camera rig on the vehicle's nose, plus full vehicle telemetry: speed, steering, pedals, gear, pose, velocity, indicators. |
| **Perception + policy** | One end-to-end network: an ImageNet-pretrained ResNet-18 that fuses the camera image with ego speed and outputs **steering, throttle and brake** directly. |
| **Control** | Steering damping with a derivative term, a rate limiter, and a fallback speed controller. It turns raw policy output into smooth, stable commands. |
| **Actuation** | Drive-by-wire: continuous analog steering, throttle and brake commands, re-applied every frame. |
| **Safety** | An explicit engage gate, a hard speed limit the policy can't override, automatic release of control on every exit or link loss, and link-health monitoring. |
| **Data engine** | Autonomous data collection behind an expert driver, recovery-view augmentation, look-ahead labels, training with honest baselines, and per-tick drive logs. |
| **Validation** | A test suite against a simulated vehicle interface, a diagnostics console with closed-loop actuation tests, and drive-log analysis. |

### Operational design domain

BeamPilot is a **lane-keeping and speed-control** system learned from demonstration. It doesn't detect when it leaves this domain, so the supervising driver keeps it inside:

| Designed for | Outside the ODD |
|---|---|
| Staying in lane on roads similar to the training data | Other traffic, pedestrians and obstacles (there's no object detection) |
| Braking into corners and holding a safe speed | Junction decisions, routing and navigation |
| Recovering from drift back toward the lane centre | Roads unlike anything in the training data |
| Speeds up to `MAX_SPEED` (22 m/s, about 80 km/h) | Reversing and parking |

---

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.png">
  <img src="docs/how-it-works-light.png" alt="Top-down view of the car with three cameras on its nose. The front camera's image is downscaled to 320×160 and fed, with speed from telemetry, into ResNet-18, whose steering, throttle and brake go back into the car. The left and right cameras only feed training data.">
</picture>

- **Three cameras sit on the vehicle's nose.** The front camera drives, and the side cameras only feed training data.
- **The front image is shrunk to 320×160** and fed to the policy together with the vehicle's speed.
- **The policy outputs steering, throttle and brake**, which go through control and safety checks and back into the vehicle.
- **The whole loop runs at 30 Hz.**

---

## How it learned to drive

BeamPilot learned by **imitation** (also called behavioural cloning). Nobody wrote driving rules, and no human drove for the dataset. **BeamNG's built-in traffic AI drove the car, and BeamPilot learned to copy it.**

The key difference is what each driver can see. BeamNG's AI drives with full knowledge of the map's road network. BeamPilot only gets camera pixels and its own speed, so it has to learn to do the same job from what it sees.

```mermaid
flowchart LR
    AI["BeamNG's traffic AI<br/>drives the car"] --> REC["BeamPilot records<br/>3 cameras + the AI's exact<br/>steering, throttle, brake"]
    REC --> LBL["Each frame is labelled with<br/>what the AI did next"]
    LBL --> TRN["ResNet-18 learns to<br/>predict those commands<br/>from image + speed"]
    TRN --> DRV["BeamPilot drives<br/>on its own"]
```

1. **Hand the car to the teacher.** `python3 src/beampilot.py record ai` switches BeamNG's AI on in traffic mode, so it follows roads and drives like a normal car.
2. **Record everything.** Fifteen times a second, BeamPilot saves all three camera images alongside the AI's exact steering, throttle and brake, read straight from the car's telemetry rather than estimated.
3. **Label with what happens next.** Each image is paired with what the AI did over the following ~2 seconds, because the camera sees road the car reaches a little later. The side-camera images get the AI's steering plus a correction back toward the lane centre. That's how BeamPilot learns to recover when it drifts, something the AI's clean driving never shows.
4. **Train.** `python3 src/train.py` teaches the network to predict those commands from the front image and the car's speed, and saves the result to `models/lanenet.pt`.

The policy in the demo came from **30 minutes** of BeamNG's AI driving. You can also record your own driving by running `record` without `ai`. The details of each step are in the [data engine](#6--data-engine) section.

---

## System architecture

```mermaid
flowchart LR
    subgraph VEH["Vehicle platform"]
        direction TB
        CAM["Camera rig<br/>left · front · right"]
        TEL["Telemetry<br/>speed · steering · pose"]
        ACT["Drive-by-wire<br/>steer · throttle · brake"]
    end

    subgraph STACK["BeamPilot stack"]
        direction TB
        PER["Perception + policy<br/>ResNet-18 + ego speed"]
        CTL["Control<br/>damping · rate limit<br/>speed controller"]
        SAF["Safety supervisor<br/>engage gate · speed cap<br/>auto-release · link health"]
        PER --> CTL --> SAF
    end

    CAM -->|"frames"| PER
    TEL -->|"state, every frame"| PER
    TEL --> CTL
    TEL --> SAF
    SAF -->|"commands"| ACT
```

The system has two halves, joined by one local link:

- **The vehicle platform** owns the sensors and actuators. It captures camera frames, publishes vehicle state every frame, and applies commands. On BeamNG.drive it's implemented as an in-game Lua module (`mod/beampilot/`).
- **The stack**, `src/beampilot.py`, runs perception, policy, control and safety at 30 Hz, and either drives or records data.

The stack never touches the platform directly. It only exchanges the [vehicle-interface messages](#1--vehicle-interface), so bringing up a new platform means implementing that interface.

---

## Quick start

The reference platform is BeamNG.drive on macOS, run through CrossOver.

**1. Install**

```bash
python3 -m pip install -r requirements.txt
brew install lua          # optional: lets the installer syntax-check the vehicle module
./scripts/install_mod.sh  # installs the vehicle interface into BeamNG
```

`torch` and `torchvision` are only needed for training and driving. They're a large download, so leave them out if you only want diagnostics or data collection.

Then restart BeamNG, or run `extensions.reload('beampilot')` in the game console (`~`). You should see `[BeamPilot] listening on 127.0.0.1:4567`.

**2. Run the pipeline**

```bash
python3 src/beampilot.py test       # diagnostics: link, sensors, actuation
python3 src/beampilot.py record ai  # data engine: the expert drives, BeamPilot records
python3 src/train.py                # train the driving policy → models/lanenet.pt
python3 src/beampilot.py            # autonomous driving. F8 engage/disengage, F9 quit
```

---

## The stack in detail

### 1 · Vehicle interface

The platform side is a TCP server on `127.0.0.1:4567` that takes **one client at a time**. Every frame it publishes the vehicle state, and it applies whatever command it last received.

```mermaid
sequenceDiagram
    autonumber
    participant S as BeamPilot stack
    participant P as Vehicle interface
    participant V as Vehicle

    S->>P: connect
    P-->>S: H,beampilot,2,userpath
    S->>P: configure sensors (M · K · V messages)
    loop every frame
        P->>V: read vehicle state
        V-->>P: steering, pedals, speed, gear…
        P-->>S: S, 32 state fields
        opt camera frame ready
            P-->>S: F,camera,path,n
        end
    end
    S->>P: C,steer,throttle,brake (engaged)
    P->>V: apply, re-applied every frame
    S->>P: N (disengaged)
    P->>V: all inputs → 0, control released
```

**Stack → vehicle**

| Message | Meaning |
|---|---|
| `C,<steer>,<throttle>,<brake>` | Take control. Steer is −1..1, pedals are 0..1, and the values are clamped on both sides. |
| `N` | Release control: all inputs go to zero. |
| `A,<mode>` | Hand the vehicle to the platform's expert driver (`traffic`, `random`, …). `stop` hands it back. |
| `M,clear` | Remove all camera definitions. |
| `M,<name>,<x>,<y>,<z>,<yaw>,<pitch>,<fov>,<w>,<h>` | Mount a camera. The offset is in metres in vehicle space: x = right, y = forward, z = up. |
| `V,<0\|1>[,<period>]` | Turn the sensors on or off, and optionally set the capture period in seconds. |
| `K,<key>,<value>` | Sensor setting: `persist`, `pinev`, `ev`, `stabilize`, `near`, `ext`, `period`. |

**Vehicle → stack**

| Message | Meaning |
|---|---|
| `H,beampilot,2,<userpath>` | Handshake. Includes the platform's data folder, so the stack can find camera frames. |
| `S,<32 fields>` | Vehicle state, sent every frame. |
| `F,<camera>,<path>,<n>` | A camera frame is ready at `<path>`. |
| `K,…` / `A,…` | Echo of an applied setting or expert-driver mode. |
| `E,<what>,<message>` | Fault report, e.g. a sensor failed to capture. |

**Vehicle state** (`S`), in order:

```
frame time
steering throttle brake clutch parkingbrake rpm wheelspeed airspeed gear fuel
px py pz  vx vy vz  dx dy dz  ux uy uz          (position, velocity, forward, up)
controlling vupd hasveh
signal_left signal_right hazard lights reverse
```

`vupd` counts completed vehicle-state updates, and the diagnostics console shows it as **VEHICLE DATA**. The link can look healthy while state updates have stopped, which would leave speed and steering reading 0.

### 2 · Sensors: the camera rig

```mermaid
flowchart TB
    subgraph RIG["Default rig (vehicle frame, top view)"]
        direction LR
        L["left<br/>x −0.9 m · yaw −4°"]
        F["front<br/>y +2.5 m · z +1.1 m · pitch −6°"]
        R["right<br/>x +0.9 m · yaw +4°"]
    end
```

- **Front camera:** the primary sensor, and the only one running while driving. It captures 800×400 at 75° FOV, downscaled to 320×160 for the policy.
- **Left/right cameras:** active only during data collection. They show the policy what drifting 0.9 m off-centre looks like, so it can learn to recover (see the [data engine](#6--data-engine)).
- **Horizon stabilisation:** the camera mount is levelled against body pitch, so the vehicle diving and squatting doesn't swing the horizon around.
- **Freshest frame wins:** a decoder thread keeps only the newest frame per camera. If decoding falls behind, stale frames are dropped rather than queued.

**Fallback sensor:** a screen capture of the simulator window, cropped to the road. With `CAMERA_SOURCE = "auto"`, the stack switches to it automatically if the rig delivers nothing for 5 s.

### 3 · Perception and policy

A single network maps what the vehicle sees, and how fast it's going, straight to driving commands.

```mermaid
flowchart LR
    IMG["front camera<br/>RGB 320×160"] --> NORM["ImageNet<br/>normalise"] --> RN["ResNet-18<br/>pretrained backbone<br/>→ 512 features"]
    SPD["ego speed m/s"] --> SC["÷ 30 → Linear(1,32) · ReLU"]
    RN --> CAT(("fuse<br/>544"))
    SC --> CAT
    CAT --> HEAD["Dropout 0.3<br/>Linear 128 · ReLU<br/>Linear 3"]
    HEAD --> O["steer · throttle · brake"]
```

- **Pretrained vision backbone.** A network trained from scratch on about 20k frames memorised them and scored only +3% over always-drive-straight. The same data through a pretrained ResNet-18 scored **+23%**, because it already understands edges, road surfaces and horizons.
- **Speed-aware.** The steering input that holds a curve at 40 km/h spins the car at 90, so a policy that can't see its speed can't steer correctly. Seeing speed also lets it **brake before a corner** instead of accelerating into one.
- **Self-contained.** Normalisation and speed scaling live inside the exported TorchScript model, so the runtime passes plain 0..1 RGB and m/s.
- **Inference runs only on fresh frames.** Rerunning on a repeated image would waste time and hand the control layer a staircase-shaped signal.

The runtime accepts other policy formats too. It probes whether the model takes `(image, speed)` or `(image)`, and whether it outputs 1 value (steer), 2 (steer + target speed) or 3 (steer + throttle + brake). Missing outputs are handled by the fallback speed controller.

### 4 · Control

The raw policy output isn't sent to the vehicle directly. `decide()` turns it into a stable command:

```mermaid
flowchart TD
    NN["policy output<br/>steer · throttle · brake"] --> DMP["steering damping<br/>want += lead · d(want)/dt<br/>slope over 0.40 s, fresh frames only"]
    DMP --> RL["rate limiter<br/>±0.20 per tick"]
    NN --> PED{"policy drives pedals?<br/>[t] toggles"}
    PED -- yes --> MP["policy throttle / brake"]
    PED -- no --> PC["speed controller<br/>hold TARGET_SPEED,<br/>ease off in corners"]
    RL --> SAF["safety supervisor"]
    MP --> SAF
    PC --> SAF
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/trace-dark.png">
  <img src="docs/trace-light.png" alt="Chart from a real drive: the policy's raw steering output compared with the smoothed steering command, a zoom showing the staircase caused by camera frames, and speed staying under the hard cap">
</picture>

This is a real 41-second drive from the drive log. The policy's raw output (blue) only changes when a new camera frame arrives, which happens on about 40% of control ticks. The control layer turns that staircase into the smooth command sent to the vehicle (orange).

**Why damping is essential.** The policy is effectively a proportional controller: it sees where the vehicle is, but not how fast the error is closing. Steering sets yaw rate, and yaw rate sets lateral position, so the system is a **double integrator**. A double integrator can't be stabilised by a proportional term at any gain, only with damping. Without damping the vehicle doesn't calm down. It ping-pongs across the lane and diverges.

**Why the damping works in seconds, not frames.** The camera runs slower than the 30 Hz control loop. A derivative counted in frames would measure camera timing instead of vehicle motion, and would fire in bursts locked to the frame rate. The slope is instead measured over a fixed time window and only updated when a new frame arrives.

**Tuned from real data.** Every drive writes a per-tick log. Replaying one showed that the live policy output jumps about 0.018 per frame, 11× noisier than offline. At a lead of 0.20 s over a 0.20 s window, the derivative term was 59% of the steering signal and tripled jitter. The shipped values (a 0.10 s lead over a 0.40 s window) keep the damping while cutting the added jitter to about a third.

**Speed compensation is off on purpose** (`STEER_SPEED_COMP`, key `y`). Scaling steering by (12/v)² also scaled down the cornering feedforward, which left the vehicle steering 30% of what a 22 m/s corner needs.

### 5 · Safety supervisor

| Mechanism | Behaviour |
|---|---|
| **Engage gate** | Nothing reaches the vehicle until you press **F8**. Pressing F8 again disengages, and control is released immediately. |
| **Clean engagement** | On engagement, the steering state and damping history reset, and the speed target starts from the current speed. There's no stale command. |
| **Hard speed limit** | Above `MAX_SPEED` the throttle is forced to 0 and braking scales with the overspeed. The limit is applied last, can't be overridden by the policy, and isn't smoothed: a limit that eases in isn't a limit. |
| **Command bounds** | Steer is clamped to −1..1 and pedals to 0..1, in the stack and again on the vehicle side. |
| **Release on every exit** | F9, `q`, Ctrl-C and exceptions all send `N` and release control. |
| **Release on link loss** | If the stack disconnects or the link errors, the vehicle side releases control on its own. |
| **Link health** | Automatic reconnect, sensor reconfiguration after a reconnect, detection of a "connected but silent" link, and vehicle-state update monitoring. |
| **No model, no drive** | Without a trained policy, the system refuses to drive. There's no untested fallback driver. |

### 6 · Data engine

```mermaid
flowchart LR
    EXP["Expert driver"] --> REC["Record<br/>3 cameras @ 15 fps<br/>+ full telemetry"]
    REC --> DS[("~/BeamPilot-data<br/>frames/ · log.csv")]
    DS --> LBL["Label<br/>look-ahead averaging<br/>recovery corrections"]
    LBL --> TRN["Train<br/>ResNet-18 · mirrored<br/>time-split validation"]
    TRN --> MDL[("models/lanenet.pt")]
    MDL --> DRV["Deploy<br/>python3 src/beampilot.py"]
    DRV --> TRC[("logs/drive_trace.csv")]
    TRC -.->|"analyse · retune"| LBL
```

#### Collection

```bash
python3 src/beampilot.py record ai  # hands the vehicle to the expert driver and records; stops it on exit
python3 src/beampilot.py record     # records while you start the expert (or drive) yourself
```

- **The expert driver** is the platform's own autopilot: BeamNG's traffic AI, which follows roads properly. Its `random` mode wanders and produces worse data.
- Each tick records all three cameras. `log.csv` gets one row per image: `frame, t, cam, steer_label`, followed by every telemetry field from `steering` onward.
- **Stops are recorded** too, since approaching and waiting at junctions is how the policy learns to brake. After 6 s at rest, recording pauses so a parked vehicle doesn't fill the disk.
- Data goes to `~/BeamPilot-data/`, outside the project, at about 0.5 GB per hour.

| Driving time | Frames | Result |
|---|---|---|
| 10 min | ~9k | Pipeline check. Do this first. |
| 30 min | ~27k | Lane keeping on the recorded roads: **the policy in the demo** |
| **1–2 h** | **~54–108k** | **Holds a lane on similar roads** |
| 4 h+, varied | 216k+ | Generalises |

Variety beats volume: 45 minutes across four roads beats 3 hours on one loop.

#### Labelling

```mermaid
flowchart LR
    RAW["expert steering<br/>(telemetry)"] --> C{"camera"}
    C -- front --> LEAD
    C -- "left / right" --> PP["+ recovery correction<br/>pure pursuit ∝ 1/v²"] --> LEAD
    LEAD["average over the next<br/>30 frames, per camera"] --> LBL["training label"]
```

- **Look-ahead labels.** The camera sees road the vehicle reaches about 1.4 s later, so the steering at the instant of a frame responds to road that's already behind it. On real recordings, the correlation between image and steering peaks at +1.36 s and is strongest when averaged over about 3 s. Throttle and brake are labelled the same way.
- **Recovery labels.** Clean expert driving only ever shows a centred vehicle, so the first time the policy drifts it's somewhere it has never been. The side cameras supply those views, labelled with a correction back toward the centre.
- **Physically scaled corrections.** Pure pursuit gives a wheel angle of about `2·L·e / (v·T)²` to rejoin the lane `T` seconds ahead from offset `e`, so the correction falls with the **square** of speed. A flat correction that suits walking pace asks for about 20× more grip than the tyres have at 22 m/s. Labels are rebuilt from raw telemetry at train time, so retuning doesn't require re-recording.

#### Training

```bash
python3 src/train.py
```

- **Mirroring:** half of each batch is flipped horizontally with steering negated. This doubles the data and removes left/right bias from the route.
- **Speed noise:** 5% jitter on the speed input stops the policy from learning "slow now, so stay slow" (causal confusion).
- **Time-ordered validation:** the last 15% of the recording is held out. Neighbouring frames are near-duplicates, so a random split would leak answers.
- **Honest scoring:** steer, throttle and brake are each scored against their own always-predict-the-mean baseline. The best epoch is exported as TorchScript, and the run ends with a verdict: *worth driving*, *weak but real*, or *learned nothing*.
- Runs on CUDA, Apple Silicon (MPS) or CPU. Images are kept as `uint8` in memory, since 25k frames as `float32` would take 15 GB.

#### Drive logs

Each autonomous drive writes `logs/drive_trace.csv` with one row per control tick: time, fresh-frame flag, camera fps, raw policy output, damped target, final steering, speed, and engagement. It's the basis for tuning the control layer.

---

## Operating BeamPilot

### Autonomous driving

```bash
python3 src/beampilot.py
```

| Key | Where | Action |
|---|---|---|
| `F8` | anywhere | **engage / disengage** |
| `F9` | anywhere | quit (releases control) |
| `q` | preview window | quit |
| `t` | preview window | pedals: policy ⇄ fixed-speed controller |
| `[` / `]` | preview window | steering damping −/+ 0.05 s |
| `y` | preview window | speed compensation on/off |

The preview window shows the front camera with a status bar: speed, gear, indicators, steering command, throttle and brake bars, fps, and `AI` or `man`.

### Diagnostics console

```bash
python3 src/beampilot.py test
```

This shows live system health plus **closed-loop actuation tests**. Each test is judged by what the vehicle actually did, according to returned telemetry, not by whether a command was sent.

```
  BeamPilot live monitor          up    42s          [q] quit
  --------------------------------------------------------------------
  ● MOD LINK      connected 127.0.0.1:4567    31.4 msg/s
  ● VEHICLE DATA  ok, 1485 updates
  ● CAMERA (mod)  3 cam(s),  8.2 fps, 214 frames
  --------------------------------------------------------------------
  WHAT THE CAR IS DOING   (read back from the game)
    steering  -0.230  [      ===|            ]
    throttle   0.650  [==============        ]
    brake      0.000  [                      ]
  --------------------------------------------------------------------
  MOTION
    speed       43.2 km/h ( 12.00 m/s)    rpm   2840   gear  3
    position  (    397.5,    919.5,  112.7)
    velocity  ( -2.63, -0.10, -0.10)   heading 183.4°
  --------------------------------------------------------------------
  PYTHON -> BEAMNG   PYTHON IS DRIVING
    [w] throttle  [b] brake  [a]/[d] steer  [x] release  [f] full test  [g] game AI off
    > car accelerated +45 km/h
```

| Key | Action |
|---|---|
| `w` / `b` | throttle / brake test (3 s) |
| `a` / `d` | steer left / right test (2.5 s) |
| `f` | full sequence: stop → accelerate → steer both ways → brake |
| `x` | abort and release control |
| `g` | expert driver on/off |
| `c` / `v` | camera rig / screen capture on/off |
| `p` | camera preview on/off |
| `1` `2` `3` | persistent view · pinned exposure · level horizon |
| `4` / `5` | near clip −/+ |
| `6` / `7` | capture period +/− |
| `8` / `9` | jpg ⇄ png · cycle render resolution |
| `,` / `.` | camera exposure (EV) −/+ |
| `q` | quit (releases control) |

---

## Configuration

All settings are constants at the top of `src/beampilot.py` and `src/train.py`.

| Setting | Default | Layer |
|---|---|---|
| `MAX_SPEED` | `22.0` m/s | safety: hard speed limit |
| `USE_MODEL_PEDALS` | `True` | policy drives throttle and brake |
| `TARGET_SPEED` | `12.0` m/s | fallback speed controller target |
| `STEER_LEAD` / `STEER_DAMP_WINDOW` | `0.10` s / `0.40` s | control: damping |
| `STEER_SMOOTH` | `0.20` | control: steering rate limit per tick |
| `SPEED_KP` / `BRAKE_KP` | `0.35` / `0.15` | control: speed controller gains |
| `FPS` | `30` | control loop rate |
| `CAMERA_SOURCE` | `"auto"` | sensors: `"mod"` (camera rig), `"screen"`, or `"auto"` |
| `CAMERAS` / `DEFAULT_CAMERA` | 3 cameras, 800×400 | sensors: rig definition |
| `CAM_WIDTH, CAM_HEIGHT` | `320, 160` | policy input size |
| `CAM_PERSIST` / `CAM_PIN_EXPOSURE` / `CAM_STABILIZE` | `True` | sensors: see [platform notes](#platform-notes-beamngdrive) |
| `RECORD_FPS` / `STOPPED_SECONDS` | `15` / `6.0` | data collection |
| `AI_MODE` | `"traffic"` | expert driver mode |
| `DATA_DIR` | `~/BeamPilot-data` | dataset location |
| `EPOCHS` / `BATCH_SIZE` / `LEARNING_RATE` | `14` / `48` / `1e-4` | training (`src/train.py`) |
| `LEAD_FRAMES` | `30` | look-ahead label window |
| `SPEED_NOISE` | `0.05` | speed-input jitter |
| `RECOVERY_*` | pure pursuit: 1.5 s preview, 2.7 m wheelbase | recovery labels |
| `VAL_SPLIT` | `0.15` | held-out tail of the recording |

---

## Testing

```bash
python3 tests/tests.py
```

No vehicle is needed. The suite runs the stack against a **simulated vehicle interface** that speaks the real protocol and has simple vehicle dynamics. It covers:

- link and state decoding
- actuation and command clamping
- expert-driver hand-over
- sensor configuration and live tuning
- reconnection
- the policy (when torch and a model are present)
- control logic, including the speed cap and rate limiting
- the overlay
- a full data-collection run end-to-end

If you have a dataset, the suite also audits it for frame count, cornering share and exposure. If a live platform is running, it adds **read-only** checks and never sends driving commands.

---

## Platform notes: BeamNG.drive

BeamNG.drive is the reference vehicle platform. Its side of the vehicle interface is an in-game Lua extension in `mod/beampilot/`, installed with `./scripts/install_mod.sh`, running on macOS through CrossOver.

- **Cameras:** retail BeamNG.drive has no API for handing pixels to a mod (`Engine.getColorBufferBase64()` is BeamNG.tech only). The extension uses `render_renderViews` instead, which renders an off-screen view from any camera pose at any resolution and saves it to disk. The images have no HUD and don't depend on what's on your monitor.
- **Vehicle state:** BeamNG runs the game engine and each vehicle in separate Lua states, and electrics only exist on the vehicle side. Every frame the extension queues a query into the vehicle, and the vehicle queues its answer back into a global table.
- **Actuation:** commands are applied with `input.event()` inside the vehicle, so the game window doesn't need focus.
- **Expert driver:** BeamNG's built-in AI, set with `ai.setMode()`.

```mermaid
flowchart LR
    GE["extension · game-engine Lua"] -->|"veh:queueLuaCommand(…)"| VL["vehicle Lua<br/>electrics.values"]
    VL -->|"obj:queueGameEngineLua(…)"| RX[("_G.BEAMPILOT_RX")]
    RX --> GE
    GE -->|"S,… every frame"| PY["BeamPilot stack"]
```

Camera capture runs round-robin, one camera per step, and double-buffered:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> idle
    idle --> warm: period elapsed · next camera<br/>set pose · pick slot A/B
    warm --> warm: wait CAM_WARMUP frames<br/>(skipped if the view is already live)
    warm --> save: ready
    save --> idle: saveToDisk(cam_name_A|B.jpg)<br/>send F,name,path,n
```

In-game console commands: `beampilot.status()`, `beampilot.restart()`, `beampilot.stop()`, `beampilot.start()`.

### Engineering constraints

These are the platform's constraints that shaped the design, each found the hard way.

| Decision | Why |
|---|---|
| Persistent render views (`CAM_PERSIST`) | Creating and destroying a view per capture makes the **whole screen flash white**. The engine designs render views for long-lived uses like split-screen and video streams. |
| Pinned camera exposure (`CAM_PIN_EXPOSURE`) | There's exactly **one** exposure object in the scene, so eye adaptation is global. A camera on auto-exposure **darkens the player's view**. |
| EV fallback of `10`, not `0` | BeamNG's EV scale runs −20..+20 with a default of 10. A fallback of 0 renders nearly black. |
| Settings go only through `K`, never `V` | `V` used to carry settings too, and silently undid every `K` sent before it. Any `K` rebuilds the views with the new setting. |
| The vehicle replies into `_G.BEAMPILOT_RX` | Looking the module up by name from the vehicle callback is a fatal Lua error. A plain global always resolves. |
| Frames travel as files | `saveToDisk` is the only way out on retail BeamNG. Sending images over the socket would be slower, because the file still has to be written first. |
| Two files per camera (`_A` / `_B`) | Double buffering, so the stack never reads a half-written frame. |
| No `takeScreenshot` for live feeds | Per call it hides the UI, toggles antialiasing and destroys the view, which causes flashing, black frames and heavy lag. |
| Three-way frame path resolution | The extension reports a Windows path inside the Wine bottle. The stack tries it as given, then mapped into the bottle, then via its own lookup of the user folder. |
| Sensors are reconfigured on every reconnect | The extension forgets everything when a client disconnects, so the stack tracks connection generations instead of assuming. |
| The indicator label is the stalk, not the lamp | The lamp blinks on and off, which would make a useless label. |
| Install through `./scripts/install_mod.sh` | A Lua syntax error only shows in game as `extension unavailable`. The installer refuses to install broken Lua. |

### Troubleshooting

| Symptom | Fix |
|---|---|
| **MOD LINK: not connected** | Load the extension: `extensions.reload('beampilot')` in the game console. |
| **MOD LINK: connected but silent** | Another BeamPilot process holds the connection. The vehicle interface takes one client. |
| **VEHICLE DATA: none** | Vehicle-state updates aren't running. Run `extensions.reload('beampilot')`. |
| **VEHICLE DATA: no car in the world** | Spawn a vehicle or leave the menu. |
| `extension unavailable` in game | Lua syntax error. Run `./scripts/install_mod.sh` with `luac` installed to see it. |
| `PORT 4567 IS BUSY` in game | `beampilot.restart()` |
| Camera: no frames after 6 s | Check the errors in the diagnostics console and `beampilot.status()`. |
| Game view darkens while cameras run | Keep exposure pinned (`CAM_PIN_EXPOSURE`, key `2`). |
| Camera image too dark or bright | Adjust EV with `,` / `.` |
| Whole screen flashes white | Keep `CAM_PERSIST = True` (key `1`). |
| Camera sees bodywork | Raise `y` in `DEFAULT_CAMERA`, or raise the near clip (`5`). |
| Vehicle ping-pongs across the lane | More damping: `]`. Then check `logs/drive_trace.csv`. |
| Steering jitters | Less damping: `[`. |
| `No model at models/lanenet.pt` | Record and train first. |
| Training says *"Learned nothing useful"* | Record more *varied* roads. |
| Screen-capture fallback is blank | Grant Screen Recording to your terminal (System Settings → Privacy & Security), then restart the terminal. |

---

## Project layout

```
BeamPilot/
├── src/
│   ├── beampilot.py            # the stack: vehicle link, sensors, policy runtime, control,
│   │                     #   safety, data collection, diagnostics console
│   └── train.py          # labelling + policy training
├── mod/beampilot/          # vehicle interface for the BeamNG.drive platform
├── scripts/
│   └── install_mod.sh    # syntax-check + install the vehicle interface into BeamNG
├── tests/
│   └── tests.py          # test suite against a simulated vehicle interface
├── models/               # trained policy (lanenet.pt), picked up automatically
├── logs/                 # drive logs, written on every autonomous drive
├── docs/                 # demo video, poster and README figures
└── requirements.txt
```

All paths are resolved from the repo root, so every command works from any directory.

---

## Known issues

These were found in code review. They're documented rather than fixed because the system can't currently be validated on the platform.

- `ModCamera.set_resolution()` edits the camera dicts in place, and they're shared with the module-level `CAMERAS` / `DEFAULT_CAMERA`. Cycling resolution in the console therefore also changes the defaults for the rest of that process.
- If data collection falls back to screen capture, every rig camera (`left`, `front`, `right`) gets the *same* screen image, and the side copies still get recovery labels. Before a long recording, check that the preview shows three different views.
- `install_mod.sh` doesn't stop when no BeamNG install is found in any CrossOver bottle. It then tries to create `/unpacked`.
- The vehicle interface passes the `A,<mode>` string straight into `ai.setMode('…')`. The server only listens on `127.0.0.1`, but a whitelist of modes would be safer.
