# -*- coding: utf-8 -*-
"""Bo dieu khien xe bang BAN PHIM (WASD / Mui ten) qua trinh duyet + Radar LiDAR 2D live.

Dung de thu du lieu LiDAR cho Bai 2 - SENSE ma KHONG can day xe (khong dinh nguoi vao tia quet)
va KHONG can tay cam Gamepad!

Co 2 cach chay (khong can cai them bat ky thu vien nao, 100% Python 3.6):
  1. Bam nut [MO BAN PHIM WASD] ngay trong Tab 2 cua `smart_city.ipynb` (dung chung LiDAR & driver).
  2. Chay doc lap tu Terminal (sieu nhe, khong can mo Jupyter):
       python3 tools/drive_sense_web.py --port 8770
     Roi mo trinh duyet tai: http://<JETSON_IP>:8770

An toan:
  - Nha phim W/S -> cat ga ve 0 ngay lap tuc.
  - Phim SPACE -> DUNG KHAN CAP (cat ga + tat ARM ngay).
  - Mat ket noi / chuyen tab trinh duyet > 0.40s -> Watchdog tu dong cat ga ve 0.
  - Lenh lai A/D tang giam muot (progressive ramp) de du lieu train 1D-CNN dep, khong giat cuc!
"""

from __future__ import print_function

import io
import json
import os
import socket
import threading
import time

try:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn
except ImportError:
    from BaseHTTPServer import BaseHTTPRequestHandler, HTTPServer
    from SocketServer import ThreadingMixIn

import cv2

from .config import load_config
from .driver import build_driver
from .lidar_io import (
    EVENT_TAG_BY_NAME,
    EVENT_TAGS,
    LidarSessionWriter,
    build_lidar_source,
    compute_sector_stats,
    load_sense_config,
    render_radar_bgr,
    resample_frame,
    save_sense_config,
)


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _clip(v, lo, hi):
    return max(lo, min(hi, float(v)))


def get_local_ip():
    """Lay IP LAN thuc cua Jetson Nano de hien link mo tu laptop."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        return s.getsockname()[0]
    except Exception:
        return '127.0.0.1'
    finally:
        try:
            s.close()
        except Exception:
            pass


class KeyboardRampController(object):
    """Chuyen phim bam (W/A/S/D/Shift) thanh (steer, throttle) muot + co Watchdog & ESC 2 nhip."""

    def __init__(self, v_fwd=0.24, v_rev=0.22, steer_max=0.88,
                 steer_ramp_s=0.18, watchdog_s=0.40):
        self.v_fwd = float(v_fwd)
        self.v_rev = float(v_rev)
        self.steer_max = float(steer_max)
        self.steer_ramp_s = max(0.04, float(steer_ramp_s))
        self.watchdog_s = max(0.15, float(watchdog_s))

        self._lock = threading.Lock()
        self.keys = {'w': False, 'a': False, 's': False, 'd': False, 'shift': False}
        self._last_rx = 0.0
        self._steer = 0.0
        self._thr = 0.0
        self._was_fwd = False
        self._rev_phase_t = 0.0
        self._in_rev_prep = False

    def reset(self):
        with self._lock:
            self.keys = {'w': False, 'a': False, 's': False, 'd': False, 'shift': False}
            self._steer = 0.0
            self._thr = 0.0
            self._was_fwd = False
            self._rev_phase_t = 0.0
            self._in_rev_prep = False

    def update_keys(self, payload):
        with self._lock:
            for k in ('w', 'a', 's', 'd', 'shift'):
                if k in payload:
                    self.keys[k] = bool(payload[k])
            self._last_rx = time.monotonic()

    def step(self, dt, now_mono=None):
        dt = max(0.005, min(0.15, float(dt)))
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            stale = (self._last_rx <= 0.0) or ((now - self._last_rx) > self.watchdog_s)
            if stale:
                w = a = s = d = sh = False
            else:
                w = self.keys['w']
                a = self.keys['a']
                s = self.keys['s']
                d = self.keys['d']
                sh = self.keys['shift']

            # 1. Lai muot (progressive ramp): giu phim A/D tang deu, nha phim tra ve 0 nhanh
            s_max = _clip(self.steer_max, 0.25, 1.0)
            if a and not d:
                tgt_s = -s_max
                rate = s_max / self.steer_ramp_s
            elif d and not a:
                tgt_s = +s_max
                rate = s_max / self.steer_ramp_s
            else:
                tgt_s = 0.0
                rate = (s_max / self.steer_ramp_s) * 1.6
            diff_s = tgt_s - self._steer
            max_ds = rate * dt
            self._steer += _clip(diff_s, -max_ds, max_ds)

            # 2. Ga tien / lui (Shift = che do cham chinh xac 75% de cua goc 90 deg)
            slow_k = 0.78 if sh else 1.0
            if w and not s:
                tgt_t = _clip(self.v_fwd * slow_k, 0.0, 0.65)
                self._was_fwd = True
                self._in_rev_prep = False
                self._rev_phase_t = 0.0
                # Tang ga em tranh giat sut ap 5V
                self._thr += _clip(tgt_t - self._thr, -3.5 * dt, 1.6 * dt)
            elif s and not w:
                # Neu vua chay tien -> nhip phanh ngan 0.12s -> neutral 0.12s -> lui (ESC 2 nhip!)
                if self._was_fwd and not self._in_rev_prep:
                    self._in_rev_prep = True
                    self._rev_phase_t = 0.0
                if self._in_rev_prep:
                    self._rev_phase_t += dt
                    if self._rev_phase_t < 0.12:
                        self._thr = -0.16
                    elif self._rev_phase_t < 0.24:
                        self._thr = 0.0
                    else:
                        self._in_rev_prep = False
                        self._was_fwd = False
                        self._thr = -_clip(self.v_rev * slow_k, 0.0, 0.55)
                else:
                    self._thr = -_clip(self.v_rev * slow_k, 0.0, 0.55)
            else:
                self._in_rev_prep = False
                self._rev_phase_t = 0.0
                self._thr = 0.0

            return round(float(self._steer), 3), round(float(self._thr), 3), stale


WEB_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>JetRacer SENSE — Dieu khien Ban phim WASD & Thu Data LiDAR</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --bd:#334155; --txt:#f1f5f9; --mut:#94a3b8; --blue:#38bdf8; --grn:#22c55e; --amb:#f59e0b; --red:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt); font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; font-size:13px; }
  .wrap { max-width:1120px; margin:0 auto; padding:12px; }
  .top { display:flex; align-items:center; justify-content:space-between; gap:10px; background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:10px 14px; margin-bottom:12px; }
  .title { font-size:16px; font-weight:700; color:var(--blue); }
  .badge { display:inline-block; padding:3px 9px; border-radius:999px; font-weight:700; font-size:12px; }
  .b-ok { background:#14532d; color:#86efac; }
  .b-warn { background:#78350f; color:#fde68a; }
  .b-rec { background:#7f1d1d; color:#fecaca; animation:pulse 1s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.55} }
  .grid { display:grid; grid-template-columns: 410px 1fr; gap:12px; }
  @media (max-width:860px){ .grid { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px; }
  .radar-box { display:flex; flex-direction:column; align-items:center; gap:8px; }
  #radar { width:380px; height:380px; border-radius:8px; border:1px solid var(--bd); background:#111827; object-fit:contain; }
  .stats { display:grid; grid-template-columns:repeat(4,1fr); gap:6px; width:100%; }
  .st { background:#0f172a; border:1px solid var(--bd); border-radius:6px; padding:6px; text-align:center; }
  .st .k { font-size:11px; color:var(--mut); }
  .st .v { font-size:15px; font-weight:700; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; }
  .btn { background:#334155; color:#fff; border:1px solid #475569; border-radius:7px; padding:8px 13px; font-size:13px; font-weight:600; cursor:pointer; }
  .btn:hover { filter:brightness(1.12); }
  .btn.grn { background:#15803d; border-color:#22c55e; }
  .btn.red { background:#b91c1c; border-color:#ef4444; }
  .btn.amb { background:#b45309; border-color:#f59e0b; }
  .btn.blu { background:#0369a1; border-color:#38bdf8; }
  .btn.big { padding:10px 18px; font-size:14px; }
  .keys { display:grid; grid-template-columns:56px 56px 56px; gap:6px; justify-content:center; margin:8px 0; }
  .kcap { height:48px; border-radius:8px; background:#0f172a; border:2px solid #475569; display:flex; flex-direction:column; align-items:center; justify-content:center; font-weight:700; font-size:15px; user-select:none; }
  .kcap span { font-size:10px; color:var(--mut); font-weight:400; }
  .kcap.on { background:#15803d; border-color:#4ade80; color:#fff; transform:scale(0.96); }
  .kcap.brk { background:#991b1b; border-color:#f87171; }
  .field { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:7px; }
  .field label { color:var(--mut); min-width:130px; }
  .field input[type=text], .field select { flex:1; background:#0f172a; color:#fff; border:1px solid var(--bd); border-radius:6px; padding:6px 8px; }
  .field input[type=range] { flex:1; }
  .val-lbl { min-width:48px; text-align:right; font-family:monospace; color:var(--blue); }
  .tags { display:flex; flex-wrap:wrap; gap:5px; margin-bottom:10px; }
  .tag { padding:5px 9px; border-radius:6px; background:#0f172a; border:1px solid var(--bd); color:var(--mut); cursor:pointer; font-weight:600; }
  .tag.on { background:#0284c7; border-color:#38bdf8; color:#fff; }
  .logs { background:#0b1220; border:1px solid var(--bd); border-radius:6px; padding:8px; font-family:monospace; font-size:11px; height:95px; overflow:auto; white-space:pre-wrap; color:#cbd5e1; }
  .hint { font-size:12px; color:var(--mut); line-height:1.5; background:#0f172a; border:1px solid var(--bd); border-radius:7px; padding:8px 10px; margin-top:8px; }
  kbd { background:#334155; border:1px solid #64748b; border-radius:4px; padding:1px 5px; font-size:11px; color:#fff; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <span class="title">JetRacer SENSE — Dieu khien Ban phim WASD</span>
      <span id="b_arm" class="badge b-warn" style="margin-left:8px;">CHUA BAT LAI</span>
      <span id="b_rec" class="badge" style="display:none;margin-left:6px;">REC</span>
    </div>
    <button class="btn red big" onclick="sendAction('estop')">DUNG KHAN CAP (SPACE)</button>
  </div>

  <div class="grid">
    <div class="card radar-box">
      <img id="radar" alt="LiDAR Radar">
      <div class="stats">
        <div class="st"><div class="k">TRUOC</div><div class="v" id="s_f">--</div></div>
        <div class="st"><div class="k">TRAI</div><div class="v" id="s_l">--</div></div>
        <div class="st"><div class="k">PHAI</div><div class="v" id="s_r">--</div></div>
        <div class="st"><div class="k">Hz / PTS</div><div class="v" id="s_hz">--</div></div>
      </div>
      <div class="stats">
        <div class="st"><div class="k">LAI (STEER)</div><div class="v" id="s_str">0.00</div></div>
        <div class="st"><div class="k">GA (THR)</div><div class="v" id="s_thr">0.00</div></div>
        <div class="st"><div class="k">DA GHI</div><div class="v" id="s_recn">0</div></div>
        <div class="st"><div class="k">TAG</div><div class="v" id="s_tag">clean</div></div>
      </div>
      <div class="logs" id="logs" style="width:100%;">Dang ket noi...</div>
    </div>

    <div class="card">
      <div class="row">
        <button id="btn_arm" class="btn amb big" onclick="toggleArm()">1. BAT LAI BAN PHIM (E)</button>
        <button id="btn_rec" class="btn grn big" onclick="toggleRec()">2. BAT DAU GHI (R)</button>
        <button class="btn blu" onclick="sendAction('save_config')">LUU CONFIG</button>
      </div>

      <div class="keys">
        <div></div>
        <div id="k_w" class="kcap">W<span>Tien</span></div>
        <div></div>
        <div id="k_a" class="kcap">A<span>Trai</span></div>
        <div id="k_s" class="kcap">S<span>Lui</span></div>
        <div id="k_d" class="kcap">D<span>Phai</span></div>
      </div>

      <hr style="border-color:var(--bd);margin:10px 0;">
      <div class="field"><label>Ma xe:</label><input id="inp_veh" type="text" value="jetracer_01" onchange="pushParams()"></div>
      <div class="field"><label>Kich ban (Session):</label>
        <select id="inp_scn" onchange="pushParams()">
          <option value="clean">clean (lai sach 2 chieu)</option>
          <option value="recovery">recovery (cuu lai sat tuong)</option>
          <option value="obstacles_c1">obstacles_c1 (1 vat can)</option>
          <option value="obstacles_c2">obstacles_c2 (nhieu vat can)</option>
          <option value="obstacles_c3">obstacles_c3 (vat can bat ngo)</option>
          <option value="dead_end">dead_end (ngo cut + lui)</option>
          <option value="val_test">val_test (bo cuc kiem thu)</option>
          <option value="calib">calib (do kich thuoc map)</option>
        </select>
      </div>
      <div style="color:var(--mut);margin-bottom:5px;">Tag live (bam phim so <kbd>1</kbd>-<kbd>5</kbd> khi dang chay):</div>
      <div class="tags" id="tag_bar">
        <div class="tag on" data-t="clean" onclick="setTag('clean')">1: clean</div>
        <div class="tag" data-t="recovery" onclick="setTag('recovery')">2: recovery</div>
        <div class="tag" data-t="obstacle" onclick="setTag('obstacle')">3: obstacle</div>
        <div class="tag" data-t="dead_end" onclick="setTag('dead_end')">4: dead_end</div>
        <div class="tag" data-t="corner_90" onclick="setTag('corner_90')">5: corner_90</div>
      </div>

      <hr style="border-color:var(--bd);margin:10px 0;">
      <div class="field"><label>Ga tien (W):</label><input id="sl_vf" type="range" min="0.14" max="0.45" step="0.01" value="0.24" oninput="updSl()"><span class="val-lbl" id="v_vf">0.24</span></div>
      <div class="field"><label>Ga lui (S):</label><input id="sl_vr" type="range" min="0.14" max="0.38" step="0.01" value="0.22" oninput="updSl()"><span class="val-lbl" id="v_vr">0.22</span></div>
      <div class="field"><label>Goc lai toi da (A/D):</label><input id="sl_st" type="range" min="0.40" max="1.00" step="0.02" value="0.88" oninput="updSl()"><span class="val-lbl" id="v_st">0.88</span></div>
      <div class="field"><label>Do muot lai (s):</label><input id="sl_rmp" type="range" min="0.06" max="0.40" step="0.02" value="0.18" oninput="updSl()"><span class="val-lbl" id="v_rmp">0.18</span></div>
      <div class="field"><label>Goc lech LiDAR (deg):</label><input id="sl_off" type="range" min="-180" max="180" step="1" value="0" oninput="updSl()"><span class="val-lbl" id="v_off">0</span></div>

      <div class="hint">
        <b>Phim tat lai xe (giu dong thoi duoc W+A, W+D, S+A, S+D):</b><br>
        <kbd>W</kbd>/<kbd>&uarr;</kbd> Tien &nbsp;|&nbsp; <kbd>S</kbd>/<kbd>&darr;</kbd> Lui &nbsp;|&nbsp;
        <kbd>A</kbd>/<kbd>&larr;</kbd> Trai &nbsp;|&nbsp; <kbd>D</kbd>/<kbd>&rarr;</kbd> Phai &nbsp;|&nbsp;
        <kbd>Shift</kbd> Chay cham 78%<br>
        <kbd>Space</kbd> DUNG KHAN CAP &nbsp;|&nbsp; <kbd>E</kbd> Bat/Tat lai &nbsp;|&nbsp;
        <kbd>R</kbd> Bat/Dung ghi &nbsp;|&nbsp; <kbd>[</kbd>/<kbd>]</kbd> Giam/Tang ga &nbsp;|&nbsp;
        <kbd>1</kbd>-<kbd>5</kbd> Doi Tag
      </div>
    </div>
  </div>
</div>

<script>
const keys = {w:false, a:false, s:false, d:false, shift:false};
let armed = false, recording = false, curTag = 'clean', initDone = false;

function isTyping() {
  const el = document.activeElement;
  return el && (el.tagName === 'INPUT' && el.type === 'text' || el.tagName === 'TEXTAREA');
}
function paintKeys() {
  for (const k of ['w','a','s','d']) {
    document.getElementById('k_' + k).classList.toggle('on', !!keys[k]);
  }
}
function postJson(url, obj) {
  return fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(obj)}).catch(()=>{});
}
function sendKeys() { postJson('/api/keys', keys); }
function sendAction(act, extra) {
  return postJson('/api/action', Object.assign({action:act}, extra || {})).then(()=>pollState());
}
function toggleArm() { sendAction(armed ? 'disarm' : 'arm'); }
function toggleRec() { sendAction(recording ? 'stop_rec' : 'start_rec'); }
function setTag(t) {
  curTag = t;
  document.querySelectorAll('#tag_bar .tag').forEach(el => el.classList.toggle('on', el.dataset.t === t));
  pushParams();
}
function updSl() {
  document.getElementById('v_vf').textContent = parseFloat(sl_vf.value).toFixed(2);
  document.getElementById('v_vr').textContent = parseFloat(sl_vr.value).toFixed(2);
  document.getElementById('v_st').textContent = parseFloat(sl_st.value).toFixed(2);
  document.getElementById('v_rmp').textContent = parseFloat(sl_rmp.value).toFixed(2);
  document.getElementById('v_off').textContent = parseInt(sl_off.value, 10);
  pushParams();
}
function pushParams() {
  sendAction('set_params', {
    vehicle_id: inp_veh.value,
    scenario: inp_scn.value,
    event_tag: curTag,
    v_fwd: parseFloat(sl_vf.value),
    v_rev: parseFloat(sl_vr.value),
    steer_max: parseFloat(sl_st.value),
    steer_ramp_s: parseFloat(sl_rmp.value),
    angle_offset_deg: parseFloat(sl_off.value),
  });
}

const mapKey = (e) => {
  const c = e.code || '';
  if (c === 'KeyW' || c === 'ArrowUp') return 'w';
  if (c === 'KeyS' || c === 'ArrowDown') return 's';
  if (c === 'KeyA' || c === 'ArrowLeft') return 'a';
  if (c === 'KeyD' || c === 'ArrowRight') return 'd';
  if (c === 'ShiftLeft' || c === 'ShiftRight') return 'shift';
  return null;
};
const tagKeys = {'Digit1':'clean','Digit2':'recovery','Digit3':'obstacle','Digit4':'dead_end','Digit5':'corner_90'};

window.addEventListener('keydown', (e) => {
  if (isTyping()) return;
  if (e.code === 'Space') { e.preventDefault(); keys.w=keys.a=keys.s=keys.d=false; paintKeys(); sendAction('estop'); return; }
  if (e.code === 'KeyE' && !e.repeat) { e.preventDefault(); toggleArm(); return; }
  if (e.code === 'KeyR' && !e.repeat) { e.preventDefault(); toggleRec(); return; }
  if (e.code === 'BracketLeft') { e.preventDefault(); sl_vf.value = Math.max(0.14, parseFloat(sl_vf.value) - 0.02).toFixed(2); updSl(); return; }
  if (e.code === 'BracketRight') { e.preventDefault(); sl_vf.value = Math.min(0.45, parseFloat(sl_vf.value) + 0.02).toFixed(2); updSl(); return; }
  if (tagKeys[e.code] && !e.repeat) { e.preventDefault(); setTag(tagKeys[e.code]); return; }
  const k = mapKey(e);
  if (k) { e.preventDefault(); if (!keys[k]) { keys[k] = true; paintKeys(); sendKeys(); } }
});
window.addEventListener('keyup', (e) => {
  const k = mapKey(e);
  if (k) { e.preventDefault(); keys[k] = false; paintKeys(); sendKeys(); }
});
window.addEventListener('blur', () => {
  keys.w=keys.a=keys.s=keys.d=keys.shift=false; paintKeys(); sendKeys();
});

// Gui trang thai phim 20Hz de nuoi Watchdog tren Jetson
setInterval(() => { if (armed || keys.w || keys.a || keys.s || keys.d) sendKeys(); }, 50);

function pollState() {
  fetch('/api/state').then(r => r.json()).then(st => {
    armed = !!st.armed;
    recording = !!st.recording;
    if (!initDone) {
      initDone = true;
      inp_veh.value = st.vehicle_id || 'jetracer_01';
      inp_scn.value = st.scenario || 'clean';
      sl_vf.value = st.v_fwd; sl_vr.value = st.v_rev; sl_st.value = st.steer_max;
      sl_rmp.value = st.steer_ramp_s; sl_off.value = st.angle_offset_deg;
      document.getElementById('v_vf').textContent = parseFloat(st.v_fwd).toFixed(2);
      document.getElementById('v_vr').textContent = parseFloat(st.v_rev).toFixed(2);
      document.getElementById('v_st').textContent = parseFloat(st.steer_max).toFixed(2);
      document.getElementById('v_rmp').textContent = parseFloat(st.steer_ramp_s).toFixed(2);
      document.getElementById('v_off').textContent = Math.round(st.angle_offset_deg);
    }
    curTag = st.event_tag || 'clean';
    document.querySelectorAll('#tag_bar .tag').forEach(el => el.classList.toggle('on', el.dataset.t === curTag));
    const ba = document.getElementById('b_arm');
    ba.textContent = armed ? 'DANG BAT LAI (WASD)' : 'CHUA BAT LAI';
    ba.className = 'badge ' + (armed ? 'b-ok' : 'b-warn');
    document.getElementById('btn_arm').textContent = armed ? 'TAT LAI BAN PHIM (E)' : '1. BAT LAI BAN PHIM (E)';
    document.getElementById('btn_arm').className = 'btn big ' + (armed ? 'red' : 'amb');
    const br = document.getElementById('b_rec');
    br.style.display = recording ? 'inline-block' : 'none';
    br.textContent = 'REC (' + st.n_written + ')';
    br.className = 'badge b-rec';
    document.getElementById('btn_rec').textContent = recording ? 'DUNG GHI (R)' : '2. BAT DAU GHI (R)';
    document.getElementById('btn_rec').className = 'btn big ' + (recording ? 'amb' : 'grn');

    document.getElementById('s_f').textContent = st.min_front_m.toFixed(2) + 'm';
    document.getElementById('s_l').textContent = st.min_left_m.toFixed(2) + 'm';
    document.getElementById('s_r').textContent = st.min_right_m.toFixed(2) + 'm';
    document.getElementById('s_hz').textContent = st.hz.toFixed(1) + ' / ' + st.pts;
    document.getElementById('s_str').textContent = (st.steer >= 0 ? '+' : '') + st.steer.toFixed(2);
    document.getElementById('s_thr').textContent = (st.throttle >= 0 ? '+' : '') + st.throttle.toFixed(2);
    document.getElementById('s_recn').textContent = st.n_written;
    document.getElementById('s_tag').textContent = curTag;
    if (st.logs) document.getElementById('logs').textContent = st.logs.join('\\n');
  }).catch(()=>{});
}
setInterval(pollState, 220);
pollState();

// Cap nhat anh Radar ~8 FPS khong chong cheo request
let loadingImg = false;
setInterval(() => {
  if (loadingImg) return;
  loadingImg = true;
  const img = new Image();
  img.onload = () => { document.getElementById('radar').src = img.src; loadingImg = false; };
  img.onerror = () => { loadingImg = false; };
  img.src = '/radar.jpg?t=' + Date.now();
}, 130);
</script>
</body>
</html>
"""


class StandaloneKeyboardSenseApp(object):
    """Chay doc lap tu Terminal (`tools/drive_sense_web.py`) khong can mo Jupyter."""

    def __init__(self, lidar_source='serial', driver_kind='nvidia',
                 vehicle_id='jetracer_01', config_path=None):
        self.root_dir = _repo_root()
        self.cfg = load_sense_config(config_path)
        self.lcfg = dict(self.cfg.get('lidar', {}))
        self.ccfg = dict(self.cfg.get('collection', {}))
        self.vcfg = dict(self.cfg.get('vehicle_geometry', {}))
        self.lidar_source_kind = str(lidar_source or self.lcfg.get('source', 'serial'))
        self.driver_kind = str(driver_kind)
        self.vehicle_id = str(vehicle_id)
        self.scenario = 'clean'
        self.event_tag = 'clean'

        out_cfg = self.ccfg.get('out_dir', 'data/sense_lidar')
        self.data_root = out_cfg if os.path.isabs(out_cfg) else os.path.join(self.root_dir, out_cfg)

        hw_cfg = load_config(os.path.join(self.root_dir, 'configs', 'hardware.yaml'))
        self.driver = build_driver(self.driver_kind, hw_cfg)
        self.source = build_lidar_source(self.lidar_source_kind, cfg=self.cfg)
        self.kb = KeyboardRampController(
            v_fwd=float(self.ccfg.get('throttle_max', 0.24)),
            v_rev=0.22,
            steer_max=float(self.ccfg.get('steering_max', 0.88)),
        )

        self._lock = threading.Lock()
        self.armed = False
        self.recording = False
        self.writer = None
        self._running = False
        self._thread = None
        self._last_seq = None
        self._last_scan_t = None
        self._scan_dts = []
        self._radar_jpg = b''
        self._stats = {'min_front_m': 4.0, 'min_left_m': 4.0, 'min_right_m': 4.0, 'min_back_m': 4.0}
        self._pts = 0
        self._steer = 0.0
        self._thr = 0.0
        self._logs = []

    def _log(self, msg):
        self._logs.append('[%s] %s' % (time.strftime('%H:%M:%S'), msg))
        if len(self._logs) > 10:
            self._logs = self._logs[-10:]

    def start(self):
        self.source.start()
        dev = getattr(self.source, 'device_info', None)
        extra = (' [%s @ %d]' % (dev['port'], dev['baudrate'])) if dev else ''
        self._log('Ket noi LiDAR (%s%s) + Driver (%s)' % (self.lidar_source_kind, extra, self.driver_kind))
        self._running = True
        self._thread = threading.Thread(target=self._loop)
        self._thread.daemon = True
        self._thread.start()
        return self

    def handle_keys(self, payload):
        self.kb.update_keys(payload)

    def handle_action(self, body):
        act = str(body.get('action', ''))
        if act == 'arm':
            self.kb.reset()
            self.armed = True
            self._log('BAT LAI BAN PHIM (WASD)!')
        elif act == 'disarm':
            self.armed = False
            self.kb.reset()
            self.driver.stop()
            self._log('Tat lai ban phim (ga=0).')
        elif act == 'estop':
            self.armed = False
            self.kb.reset()
            self.driver.stop()
            self._log('!!! DUNG KHAN CAP (SPACE) !!!')
        elif act == 'start_rec':
            with self._lock:
                if not self.recording:
                    self.writer = LidarSessionWriter(
                        out_root=self.data_root, scenario=self.scenario,
                        vehicle_id=self.vehicle_id, lidar_cfg=self.lcfg,
                        metadata={'source_backend': self.lidar_source_kind, 'drive_mode': 'keyboard_web'},
                    )
                    self.recording = True
                    self._log('DANG GHI -> %s' % os.path.basename(self.writer.session_dir))
        elif act == 'stop_rec':
            with self._lock:
                wr = self.writer if self.recording else None
                self.recording = False
                self.writer = None
            if wr is not None:
                sdir = wr.close()
                self._log('DA LUU %d scans -> %s' % (wr.n_written, os.path.basename(sdir)))
        elif act == 'set_params':
            if 'vehicle_id' in body:
                self.vehicle_id = str(body['vehicle_id'] or 'jetracer_01')
            if 'scenario' in body:
                self.scenario = str(body['scenario'] or 'clean')
            if 'event_tag' in body:
                self.event_tag = str(body['event_tag'] or 'clean')
            if 'v_fwd' in body:
                self.kb.v_fwd = float(body['v_fwd'])
            if 'v_rev' in body:
                self.kb.v_rev = float(body['v_rev'])
            if 'steer_max' in body:
                self.kb.steer_max = float(body['steer_max'])
            if 'steer_ramp_s' in body:
                self.kb.steer_ramp_s = max(0.04, float(body['steer_ramp_s']))
            if 'angle_offset_deg' in body:
                self.lcfg['angle_offset_deg'] = float(body['angle_offset_deg'])
        elif act == 'save_config':
            p = save_sense_config({'lidar': {'angle_offset_deg': float(self.lcfg.get('angle_offset_deg', 0.0))}})
            self._log('Da luu config -> %s' % os.path.basename(p))

    def get_state(self):
        hz = (len(self._scan_dts) / sum(self._scan_dts)) if self._scan_dts and sum(self._scan_dts) > 0 else 0.0
        n_w = self.writer.n_written if (self.recording and self.writer is not None) else 0
        return {
            'armed': bool(self.armed),
            'recording': bool(self.recording),
            'n_written': int(n_w),
            'hz': round(hz, 1),
            'pts': int(self._pts),
            'min_front_m': round(float(self._stats['min_front_m']), 3),
            'min_left_m': round(float(self._stats['min_left_m']), 3),
            'min_right_m': round(float(self._stats['min_right_m']), 3),
            'min_back_m': round(float(self._stats['min_back_m']), 3),
            'steer': round(float(self._steer), 3),
            'throttle': round(float(self._thr), 3),
            'vehicle_id': self.vehicle_id,
            'scenario': self.scenario,
            'event_tag': self.event_tag,
            'v_fwd': round(float(self.kb.v_fwd), 2),
            'v_rev': round(float(self.kb.v_rev), 2),
            'steer_max': round(float(self.kb.steer_max), 2),
            'steer_ramp_s': round(float(self.kb.steer_ramp_s), 2),
            'angle_offset_deg': round(float(self.lcfg.get('angle_offset_deg', 0.0)), 1),
            'logs': list(reversed(self._logs)),
        }

    def get_radar_jpg(self):
        return self._radar_jpg

    def _loop(self):
        last_ctrl_t = time.monotonic()
        last_vis_t = 0.0
        while self._running:
            now = time.monotonic()
            dt = now - last_ctrl_t
            last_ctrl_t = now

            if self.armed:
                st_cmd, th_cmd, _stale = self.kb.step(dt, now_mono=now)
                self._steer, self._thr = st_cmd, th_cmd
                self.driver.set(st_cmd, th_cmd)
            else:
                self._steer, self._thr = 0.0, 0.0

            fr, seq = self.source.read(wait_s=0.02, last_seq=self._last_seq)
            if fr is not None and seq != self._last_seq:
                self._last_seq = seq
                t_s = time.monotonic()
                if self._last_scan_t is not None and t_s > self._last_scan_t:
                    self._scan_dts.append(t_s - self._last_scan_t)
                    if len(self._scan_dts) > 20:
                        self._scan_dts.pop(0)
                self._last_scan_t = t_s

                angle_off = float(self.lcfg.get('angle_offset_deg', 0.0))
                inv_ang = bool(self.lcfg.get('invert_angle', False))
                rmin = float(self.lcfg.get('min_range_m', 0.12))
                rmax = float(self.lcfg.get('max_range_m', 4.0))
                r360, v360 = resample_frame(fr, 360, rmin, rmax, angle_off, inv_ang)
                self._stats = compute_sector_stats(r360, v360, max_range_m=rmax)
                self._pts = int((v360 > 0).sum())

                with self._lock:
                    if self.recording and self.writer is not None:
                        self.writer.write(
                            fr, steer_raw=self._steer, throttle_raw=self._thr,
                            steer_cmd=self._steer, throttle_cmd=self._thr,
                            event_tag=EVENT_TAG_BY_NAME.get(self.event_tag, 0),
                        )

                if t_s - last_vis_t >= 0.12:
                    last_vis_t = t_s
                    hz = (len(self._scan_dts) / sum(self._scan_dts)) if self._scan_dts and sum(self._scan_dts) > 0 else 0.0
                    rec_n = self.writer.n_written if (self.recording and self.writer is not None) else 0
                    img = render_radar_bgr(
                        r360, v360, size=380, max_range_m=3.2,
                        vehicle_len_m=float(self.vcfg.get('length_m', 0.25)),
                        vehicle_wid_m=float(self.vcfg.get('width_m', 0.16)),
                        steer_cmd=self._steer, throttle_cmd=self._thr,
                        status_lines=[
                            'F=%.2fm L=%.2fm R=%.2fm | %.1fHz (%d pts)' % (
                                self._stats['min_front_m'], self._stats['min_left_m'],
                                self._stats['min_right_m'], hz, self._pts),
                            'WASD=%s | REC=%s(%d) | s=%+.2f t=%+.2f' % (
                                'ON' if self.armed else 'OFF', 'ON' if self.recording else 'OFF',
                                rec_n, self._steer, self._thr),
                        ],
                    )
                    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                    if ok:
                        self._radar_jpg = buf.tobytes()

    def close(self):
        self._running = False
        self.armed = False
        try:
            self.driver.stop()
        except Exception:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self.recording and self.writer is not None:
            self.writer.close()
            self.recording = False
            self.writer = None
        try:
            self.source.stop()
        except Exception:
            pass
        try:
            self.driver.close()
        except Exception:
            pass


class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class SenseKeyboardWebServer(object):
    """HTTP server nhe phuc vu trang dieu khien WASD (dung chung duoc cho ca Tab 2 lan CLI)."""

    def __init__(self, controller_adapter, host='0.0.0.0', port=8770):
        self.adapter = controller_adapter
        self.host = str(host)
        self.port = int(port)
        self._httpd = None
        self._thread = None

    def start(self):
        adapter = self.adapter

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, code, ctype, data):
                if not isinstance(data, bytes):
                    data = data.encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split('?', 1)[0]
                if path in ('/', '/index.html'):
                    self._send(200, 'text/html; charset=utf-8', WEB_HTML)
                elif path == '/api/state':
                    self._send(200, 'application/json', json.dumps(adapter.get_state()))
                elif path == '/radar.jpg':
                    jpg = adapter.get_radar_jpg()
                    if jpg:
                        self._send(200, 'image/jpeg', jpg)
                    else:
                        self._send(204, 'text/plain', b'')
                else:
                    self._send(404, 'text/plain', b'Not found')

            def do_POST(self):
                path = self.path.split('?', 1)[0]
                clen = int(self.headers.get('Content-Length', '0') or '0')
                raw = self.rfile.read(clen) if clen > 0 else b'{}'
                try:
                    body = json.loads(raw.decode('utf-8', 'replace'))
                except Exception:
                    body = {}
                if path == '/api/keys':
                    adapter.handle_keys(body)
                    self._send(200, 'application/json', b'{"ok":true}')
                elif path == '/api/action':
                    adapter.handle_action(body)
                    self._send(200, 'application/json', b'{"ok":true}')
                else:
                    self._send(404, 'text/plain', b'Not found')

        self._httpd = _ThreadingHTTPServer((self.host, self.port), _Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever)
        self._thread.daemon = True
        self._thread.start()
        return self

    @property
    def url(self):
        return 'http://%s:%d' % (get_local_ip(), self.port)

    def stop(self):
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
