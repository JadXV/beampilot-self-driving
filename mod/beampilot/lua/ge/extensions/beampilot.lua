local M = {}

M.dependencies = { 'render_renderViews' }

local socket = require('socket')

local PORT = 4567
local HOST = '127.0.0.1'

local server = nil
local client = nil
local rxbuf = ''

_G.BEAMPILOT_RX = _G.BEAMPILOT_RX or {
  steering = 0, throttle = 0, brake = 0, clutch = 0, parkingbrake = 0,
  rpm = 0, wheelspeed = 0, airspeed = 0, gear = 0, fuel = 0,
  sigL = 0, sigR = 0, hazard = 0, lights = 0, reverse = 0,
  n = 0,
}
local v = _G.BEAMPILOT_RX

local controlling = false
local lastCmd = { steer = 0, throttle = 0, brake = 0 }
local frame = 0
local elapsed = 0

local CAM_DIR = 'beampilot/'

local cameras = {
  { name = 'front', x = 0.0, y = 0.6, z = 1.25, yaw = 0, pitch = -4,
    fov = 75, w = 320, h = 160 },
}

local camIndex = 0
local camPeriod = 0
local camNextAt = 0
local camCount = 0
local camEnabled = false
local camPingPong = {}

local camEV = nil
local camPinEV = true
local camStabilize = true
local camExt = 'jpg'
local camNear = 0.15

local function camFile(cam, slot)
  return CAM_DIR .. 'cam_' .. cam.name .. '_' .. slot .. '.' .. camExt
end

local camWarned = false
local camViews = {}

local function mainViewEV()
  local ok, ev = pcall(function()
    local o = scenetree.findObject('PostEffectLocalExposureObject')
    return o and o.manualEV or nil
  end)
  if ok then return ev end
  return nil
end

local function getCamView(cam)
  local rv = camViews[cam.name]
  if rv then return rv end

  local vname = 'beampilot_' .. cam.name
  rv = RenderViewManagerInstance:getOrCreateView(vname)
  rv.luaOwned = true
  rv.renderCubemap = false
  rv.namedTexTargetColor = vname
  rv.renderEditorIcons = false

  if camPinEV then
    rv.useManualEV = true
    rv.manualEV = camEV or mainViewEV() or 10
  end

  camViews[cam.name] = rv
  return rv
end

local function destroyCamViews()
  for _, rv in pairs(camViews) do
    pcall(function() RenderViewManagerInstance:destroyView(rv) end)
  end
  camViews = {}
end

local CAM_WARMUP = 2

local camState = 'idle'
local camWarm = 0
local camWasLive = {}
local camPending = nil
local camFails = 0
local camPersist = true

local function captureStep(veh)
  if #cameras == 0 then return end

  if not RenderViewManagerInstance then
    if not camWarned then
      camWarned = true
      local msg = 'RenderViewManagerInstance unavailable - cameras cannot render'
      log('E', 'beampilot', msg)
      print('[BeamPilot] ' .. msg)
      if client then client:send('E,camera,' .. msg .. '\n') end
    end
    camEnabled = false
    return
  end

  if camState == 'idle' then
    if elapsed < camNextAt then return end

    camIndex = (camIndex % #cameras) + 1
    local cam = cameras[camIndex]

    local pos = veh:getPosition()
    local fwd = veh:getDirectionVector()
    local up = veh:getDirectionVectorUp()
    local right = fwd:cross(up):normalized()

    if camStabilize then
      local flat = vec3(fwd.x, fwd.y, 0)
      if flat:length() > 1e-4 then
        fwd = flat:normalized()
        up = vec3(0, 0, 1)
        right = fwd:cross(up):normalized()
      end
    end

    local camPos = pos + right * (cam.x or 0)
                       + fwd * (cam.y or 0)
                       + up * (cam.z or 0)

    local yaw = math.rad(cam.yaw or 0)
    local pitch = math.rad(cam.pitch or 0)
    local look = (fwd * math.cos(yaw) + right * math.sin(yaw)):normalized()
    look = (look * math.cos(pitch) + up * math.sin(pitch)):normalized()

    local slot = (camPingPong[cam.name] == 'A') and 'B' or 'A'
    camPingPong[cam.name] = slot

    local ok, err = pcall(function()
      local w, h = cam.w or 320, cam.h or 160
      local rv = getCamView(cam)

      local q = quatFromDir(look, up)
      local mat = QuatF(q.x, q.y, q.z, q.w):getMatrix()
      mat:setPosition(camPos)
      rv.cameraMatrix = mat
      rv.resolution = Point2I(w, h)
      rv.viewPort = RectI(0, 0, w, h)
      rv.frustum = Frustum.construct(false, math.rad(cam.fov or 75),
                                     w / h, camNear, 2000)
      rv.fov = cam.fov or 75
    end)
    if not ok then
      log('E', 'beampilot', 'camera setup failed: ' .. tostring(err))
      camEnabled = false
      if client then client:send('E,camera,' .. tostring(err) .. '\n') end
      return
    end

    camPending = { cam = cam, path = camFile(cam, slot) }
    camWarm = 0
    camState = 'warm'

    if not (camPersist and camWasLive[cam.name]) then return end
    camWarm = CAM_WARMUP
  end

  camWarm = camWarm + 1
  if camWarm < CAM_WARMUP then return end

  local p = camPending
  camPending = nil
  camState = 'idle'
  camNextAt = elapsed + camPeriod
  if not p then return end

  local ok, err = pcall(function()
    local rv = camViews[p.cam.name]
    if not rv then return end

    if rv:saveToDisk(p.path) then
      camFails = 0
      camWasLive[p.cam.name] = true
      camCount = camCount + 1

      if client then
        client:send('F,' .. p.cam.name .. ',' .. p.path .. ',' .. camCount .. '\n')
      end
    else
      camFails = camFails + 1
      if camFails == 5 and client then
        client:send('E,camera,saveToDisk keeps failing for ' .. p.cam.name .. '\n')
      end
    end

    if not camPersist then
      RenderViewManagerInstance:destroyView(rv)
      camViews[p.cam.name] = nil
    end
  end)
  if not ok then
    log('E', 'beampilot', 'camera save failed: ' .. tostring(err))
    camEnabled = false
    if client then client:send('E,camera,' .. tostring(err) .. '\n') end
  end
end

function M.start()
  M.stop()
  local s, err = socket.tcp()
  if not s then
    log('E', 'beampilot', 'could not create socket: ' .. tostring(err))
    return
  end
  s:setoption('reuseaddr', true)
  local ok, berr = s:bind(HOST, PORT)
  if not ok then
    log('E', 'beampilot', 'bind failed on ' .. HOST .. ':' .. PORT .. ' - ' .. tostring(berr))
    print('[BeamPilot] PORT ' .. PORT .. ' IS BUSY (' .. tostring(berr) .. ')')
    print('[BeamPilot] an old copy may still hold it - try beampilot.restart()')
    return
  end
  s:listen(1)
  s:settimeout(0)
  server = s
  log('I', 'beampilot', 'listening on ' .. HOST .. ':' .. PORT)
  print('[BeamPilot] listening on ' .. HOST .. ':' .. PORT)
end

function M.stop()
  camEnabled = false
  destroyCamViews()
  if client then client:close(); client = nil end
  if server then server:close(); server = nil end
  controlling = false
  rxbuf = ''
end

function M.restart()
  print('[BeamPilot] restarting server...')
  M.stop()
  M.start()
end

function M.status()
  print('[BeamPilot] server: ' .. (server and 'listening on ' .. PORT or 'stopped'))
  print('[BeamPilot] client: ' .. (client and 'CONNECTED' or 'none'))
  print('[BeamPilot] controlling: ' .. tostring(controlling))
  print(string.format('[BeamPilot] last steering=%.3f throttle=%.3f brake=%.3f',
    lastCmd.steer, lastCmd.throttle, lastCmd.brake))
  print(string.format('[BeamPilot] vehicle steering=%.3f speed=%.1f m/s',
    v.steering, v.wheelspeed))
  print(string.format(
    '[BeamPilot] cameras: %d defined, %s, %d captured | %s %s %s near=%.2f',
    #cameras, camEnabled and 'ENABLED' or 'off', camCount,
    camPersist and 'persistent' or 'cycled',
    camPinEV and 'pinnedEV' or 'autoEV',
    camStabilize and 'level' or 'body', camNear))
  if (v.n or 0) == 0 then
    print('[BeamPilot] !! NO vehicle data yet - electrics round-trip is not working')
  else
    print(string.format('[BeamPilot] vehicle updates received: %d', v.n))
  end
end

local function pullVehicleData(veh)
  veh:queueLuaCommand([[
    local e = electrics.values
    local g = e.gearIndex or e.gear_index or 0
    if type(g) ~= 'number' then g = 0 end

    local function b(x) return (x and x ~= 0) and 1 or 0 end
    obj:queueGameEngineLua(string.format(
      'local r = BEAMPILOT_RX; if r then ' ..
      'r.steering=%f r.throttle=%f r.brake=%f r.clutch=%f r.parkingbrake=%f ' ..
      'r.rpm=%f r.wheelspeed=%f r.airspeed=%f r.gear=%f r.fuel=%f ' ..
      'r.sigL=%d r.sigR=%d r.hazard=%d r.lights=%d r.reverse=%d ' ..
      'r.n=(r.n or 0)+1 end',
      e.steering_input or e.steering or 0,
      e.throttle or 0, e.brake or 0, e.clutch or 0, e.parkingbrake or 0,
      e.rpm or 0, e.wheelspeed or 0, e.airspeed or 0, g, e.fuel or 0,
      b(e.signal_left_input), b(e.signal_right_input),
      b(e.hazard_enabled or e.hazard),
      math.floor(tonumber(e.lights_state or e.lights) or 0),
      b(e.reverse)))
  ]])
end

local function applyControl(veh, steer, throttle, brake)
  veh:queueLuaCommand(string.format(
    "input.event('steering', %f, FILTER_DIRECT) " ..
    "input.event('throttle', %f, FILTER_DIRECT) " ..
    "input.event('brake', %f, FILTER_DIRECT)",
    steer, throttle, brake))
end

local function releaseControl(veh)
  veh:queueLuaCommand(
    "input.event('steering', 0, FILTER_DIRECT) " ..
    "input.event('throttle', 0, FILTER_DIRECT) " ..
    "input.event('brake', 0, FILTER_DIRECT)")
end

local function handleLine(line, veh)
  local kind = line:sub(1, 1)

  if kind == 'C' then
    local steer, throttle, brake = line:match('^C,([^,]+),([^,]+),([^,]+)')
    if steer then
      lastCmd.steer = tonumber(steer) or 0
      lastCmd.throttle = tonumber(throttle) or 0
      lastCmd.brake = tonumber(brake) or 0

      lastCmd.steer = math.max(-1, math.min(1, lastCmd.steer))
      lastCmd.throttle = math.max(0, math.min(1, lastCmd.throttle))
      lastCmd.brake = math.max(0, math.min(1, lastCmd.brake))
      controlling = true
      if veh then applyControl(veh, lastCmd.steer, lastCmd.throttle, lastCmd.brake) end
    end

  elseif kind == 'N' then
    controlling = false
    lastCmd.steer, lastCmd.throttle, lastCmd.brake = 0, 0, 0
    if veh then releaseControl(veh) end

  elseif kind == 'V' then
    local on, period = line:match('^V,([^,]+),?([^,]*)')
    camEnabled = (on == '1')
    local p = tonumber(period)
    if p then camPeriod = math.max(0, p) end
    camNextAt = 0
    camWarned = false
    camFails = 0
    camState = 'idle'
    camPending = nil
    if not camEnabled then destroyCamViews() end
    print('[BeamPilot] cameras ' .. (camEnabled and 'ON' or 'off') ..
          (camPersist and ' persistent' or ' cycled') ..
          (camPinEV and ' pinnedEV' or ' autoEV') ..
          (camStabilize and ' level' or ' body') .. ' .' .. camExt)

  elseif kind == 'A' then
    local mode = line:match('^A,(.+)')
    if mode and veh then
      controlling = false
      lastCmd.steer, lastCmd.throttle, lastCmd.brake = 0, 0, 0
      veh:queueLuaCommand(string.format("ai.setMode('%s')", mode))
      print('[BeamPilot] game AI mode: ' .. mode)
      if client then client:send('A,' .. mode .. '\n') end
    end

  elseif kind == 'K' then
    local k, val = line:match('^K,([^,]+),(.*)')
    if k then
      if k == 'persist' then camPersist = (val == '1')
      elseif k == 'pinev' then camPinEV = (val == '1')
      elseif k == 'ev' then camEV = tonumber(val)
      elseif k == 'stabilize' then camStabilize = (val == '1')
      elseif k == 'near' then camNear = tonumber(val) or 0.15
      elseif k == 'ext' then camExt = val
      elseif k == 'period' then camPeriod = tonumber(val) or 0.2
      end
      destroyCamViews()
      camState = 'idle'
      camPending = nil
      camWasLive = {}
      print(string.format('[BeamPilot] %s = %s', tostring(k), tostring(val)))
      if client then client:send('K,' .. k .. ',' .. val .. '\n') end
    end

  elseif kind == 'M' then
    if line == 'M,clear' then
      cameras = {}
      camPingPong = {}
      camIndex = 0
      destroyCamViews()
    else
      local n, x, y, z, yw, pt, fv, w, h = line:match(
        '^M,([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+)')
      if n then
        cameras[#cameras + 1] = {
          name = n, x = tonumber(x), y = tonumber(y), z = tonumber(z),
          yaw = tonumber(yw), pitch = tonumber(pt), fov = tonumber(fv),
          w = math.floor(tonumber(w)), h = math.floor(tonumber(h)),
        }
        print('[BeamPilot] camera "' .. n .. '" added (' .. #cameras .. ' total)')
      end
    end
  end
end

local function sendState(veh)
  local zero = vec3(0, 0, 0)
  local pos, vel, dir, up = zero, zero, zero, zero
  if veh then
    pos = veh:getPosition()
    vel = veh:getVelocity()
    dir = veh:getDirectionVector()
    up = veh:getDirectionVectorUp()
  end

  local line = string.format(
    'S,%d,%.4f,' ..
    '%.5f,%.5f,%.5f,%.5f,%.5f,' ..
    '%.2f,%.4f,%.4f,%d,%.4f,' ..
    '%.3f,%.3f,%.3f,' ..
    '%.4f,%.4f,%.4f,' ..
    '%.5f,%.5f,%.5f,' ..
    '%.5f,%.5f,%.5f,' ..
    '%d,%d,%d,' ..
    '%d,%d,%d,%d,%d\n',
    frame, elapsed,
    v.steering, v.throttle, v.brake, v.clutch, v.parkingbrake,
    v.rpm, v.wheelspeed, v.airspeed, math.floor(v.gear), v.fuel,
    pos.x, pos.y, pos.z,
    vel.x, vel.y, vel.z,
    dir.x, dir.y, dir.z,
    up.x, up.y, up.z,
    controlling and 1 or 0, v.n or 0, veh and 1 or 0,
    v.sigL or 0, v.sigR or 0, v.hazard or 0, v.lights or 0, v.reverse or 0)

  local ok, err = client:send(line)
  if not ok and err ~= 'timeout' then
    log('I', 'beampilot', 'client gone (' .. tostring(err) .. ')')
    client:close()
    client = nil
    controlling = false
    camEnabled = false
    rxbuf = ''
    if veh then releaseControl(veh) end
  end
end

function M.onUpdate(dtReal, dtSim, dtRaw)
  if not server then return end
  frame = frame + 1
  elapsed = elapsed + (dtReal or 0)

  if not client then
    local c = server:accept()
    if c then
      c:settimeout(0)
      c:setoption('tcp-nodelay', true)
      client = c
      rxbuf = ''
      print('[BeamPilot] Python connected')

      local userPath = ''
      local okp, p = pcall(function() return FS:getUserPath() end)
      if okp and p then userPath = tostring(p):gsub('\\', '/') end
      client:send('H,beampilot,2,' .. userPath .. '\n')
    else
      return
    end
  end

  local veh = be:getPlayerVehicle(0)

  while true do
    local data, err, partial = client:receive(4096)
    local chunk = data or partial
    if chunk and #chunk > 0 then
      rxbuf = rxbuf .. chunk
    else
      if err and err ~= 'timeout' then
        log('I', 'beampilot', 'read error: ' .. tostring(err))
        client:close(); client = nil; controlling = false; rxbuf = ''
        if veh then releaseControl(veh) end
        return
      end
      break
    end
  end

  while true do
    local nl = rxbuf:find('\n')
    if not nl then break end
    local line = rxbuf:sub(1, nl - 1):gsub('\r', '')
    rxbuf = rxbuf:sub(nl + 1)
    if #line > 0 then handleLine(line, veh) end
  end

  if veh then
    if controlling then
      applyControl(veh, lastCmd.steer, lastCmd.throttle, lastCmd.brake)
    end
    pullVehicleData(veh)
  end

  sendState(veh)

  if veh and camEnabled then
    captureStep(veh)
  end
end

function M.onExtensionLoaded()
  _G.beampilot = M
  pcall(function()
    if not FS:directoryExists(CAM_DIR) then FS:directoryCreate(CAM_DIR, true) end
  end)
  log('I', 'beampilot', 'loaded')
  M.start()
  return true
end

function M.onExtensionUnloaded()
  local veh = be:getPlayerVehicle(0)
  if veh and controlling then releaseControl(veh) end
  M.stop()
  if _G.beampilot == M then _G.beampilot = nil end
  log('I', 'beampilot', 'unloaded')
end

function M.onVehicleSwitched(oldId, newId)
  controlling = false
  lastCmd.steer, lastCmd.throttle, lastCmd.brake = 0, 0, 0
end

function M.onClientEndMission()
  controlling = false
end

return M
