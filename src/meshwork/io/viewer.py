"""Self-contained interactive Three.js browser studio viewer for inspecting exported GLB assets."""

from __future__ import annotations

import base64
from pathlib import Path

_VIEWER_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__ — Meshwork Studio</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #14171d; color: #e6ebf2; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; overflow: hidden; }
  #hud {
    position: fixed; top: 14px; left: 14px; z-index: 10;
    background: rgba(18, 22, 29, 0.86); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.12); border-radius: 10px;
    padding: 12px 14px; max-width: 280px; font-size: 12px; line-height: 1.5;
  }
  #hud h1 { font-size: 14px; font-weight: 700; margin-bottom: 4px; color: #7dd3fc; }
  #stats { color: #94a3b8; margin-bottom: 10px; font-family: ui-monospace, monospace; font-size: 11px; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  button {
    background: #232a36; color: #e2e8f0; border: 1px solid rgba(255,255,255,0.14);
    border-radius: 6px; padding: 5px 9px; font-size: 11px; cursor: pointer;
  }
  button:hover { background: #313b4c; border-color: #7dd3fc; }
  button.active { background: #0284c7; color: #fff; border-color: #38bdf8; }
  #parts { max-height: 220px; overflow-y: auto; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 8px; margin-top: 6px; }
  .part-row { display: flex; align-items: center; gap: 6px; padding: 2px 0; font-size: 11px; color: #cbd5e1; }
  canvas { display: block; width: 100vw; height: 100vh; }
</style>
</head>
<body>
<div id="hud">
  <h1>__TITLE__</h1>
  <div id="stats">Loading GLB...</div>
  <div class="btn-row">
    <button onclick="setCam('hero')">Hero</button>
    <button onclick="setCam('front')">Front</button>
    <button onclick="setCam('side')">Side</button>
    <button onclick="setCam('top')">Top</button>
    <button id="btnWire" onclick="toggleWire()">Wireframe</button>
    <button id="btnGrid" class="active" onclick="toggleGrid()">Grid</button>
  </div>
  <div class="btn-row" id="clips"></div>
  <div id="parts"></div>
</div>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
  }
}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const GLB_B64 = "__GLB_BASE64__";
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x161a22);

const camera = new THREE.PerspectiveCamera(38, innerWidth / innerHeight, 0.005, 500);
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

// A softly lit room to reflect: without one, metals render almost black
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.85;

// Three-point rig on top, for direction and shadows
const key = new THREE.DirectionalLight(0xfff5e4, 1.8);
key.position.set(6, 10, 8);
key.castShadow = true;
scene.add(key);
const fill = new THREE.DirectionalLight(0xb8d4ff, 0.4);
fill.position.set(-7, 5, 4);
scene.add(fill);
const rim = new THREE.DirectionalLight(0xffe1c6, 0.8);
rim.position.set(-3, 6, -9);
scene.add(rim);

// Parts joined by material arrive as `body_1`, `body_2`: name those by their material instead
const label = (obj) => obj.parent && obj.parent !== rootObj && obj.parent.isGroup && obj.material.name
  ? `${obj.parent.name} · ${obj.material.name}` : obj.name || 'mesh';

let mixer = null;
const clock = new THREE.Clock();
let grid = null, rootObj = null, center = new THREE.Vector3(), radius = 1.0, wireOn = false;

const raw = Uint8Array.from(atob(GLB_B64), c => c.charCodeAt(0));
new GLTFLoader().parse(raw.buffer, '', (gltf) => {
  rootObj = gltf.scene;
  scene.add(rootObj);
  let tris = 0;
  const partsEl = document.getElementById('parts');
  rootObj.traverse(obj => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      const g = obj.geometry;
      tris += g.index ? g.index.count / 3 : g.attributes.position.count / 3;
      const row = document.createElement('label');
      row.className = 'part-row';
      const cb = document.createElement('input');
      cb.type = 'checkbox'; cb.checked = true;
      cb.onchange = () => { obj.visible = cb.checked; };
      row.appendChild(cb);
      row.appendChild(document.createTextNode(label(obj)));
      partsEl.appendChild(row);
    }
  });
  const box = new THREE.Box3().setFromObject(rootObj);
  const size = box.getSize(new THREE.Vector3());
  box.getCenter(center);
  radius = Math.max(size.length() * 0.5, 0.1);
  key.position.copy(center).addScaledVector(new THREE.Vector3(6, 10, 8).normalize(), radius * 3);
  key.target.position.copy(center);
  scene.add(key.target);
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.normalBias = radius * 0.004;
  Object.assign(key.shadow.camera, { left: -radius, right: radius, top: radius, bottom: -radius, near: radius, far: radius * 5 });
  key.shadow.camera.updateProjectionMatrix();
  grid = new THREE.GridHelper(Math.max(radius * 4, 2), 20, 0x475569, 0x263042);
  grid.position.y = box.min.y;
  scene.add(grid);
  document.getElementById('stats').textContent =
    `${Math.round(tris).toLocaleString()} tris | ${size.x.toFixed(3)} × ${size.y.toFixed(3)} × ${size.z.toFixed(3)} m`;
  window.setCam('hero');

  // One button per animation clip. Clips named `loop` repeat; the others play forward, then back on the next click
  mixer = gltf.animations.length ? new THREE.AnimationMixer(rootObj) : null;
  for (const clip of gltf.animations) {
    const action = mixer.clipAction(clip);
    const repeats = /^(loop|cycle)|(loop|cycle)$/i.test(clip.name);
    action.setLoop(repeats ? THREE.LoopRepeat : THREE.LoopOnce);
    action.clampWhenFinished = true;
    const btn = document.createElement('button');
    btn.textContent = `▶ ${clip.name}`;
    let forward = false;
    btn.onclick = () => {
      forward = !forward;
      btn.classList.toggle('active', forward);
      if (repeats) { action.paused = !forward; if (forward) action.play(); return; }
      const from = action.isRunning() ? action.time : forward ? 0 : clip.duration;
      action.reset().play();
      action.time = from;
      action.timeScale = forward ? 1 : -1;
    };
    document.getElementById('clips').appendChild(btn);
  }
});

window.setCam = (preset) => {
  const d = radius * 2.4;
  controls.target.copy(center);
  if (preset === 'front') camera.position.set(center.x, center.y, center.z + d);
  else if (preset === 'side') camera.position.set(center.x + d, center.y, center.z);
  else if (preset === 'top') camera.position.set(center.x, center.y + d, center.z + 0.001 * d);
  else camera.position.set(center.x + d * 0.72, center.y + d * 0.48, center.z + d * 0.78);
  controls.update();
};
window.toggleWire = () => {
  wireOn = !wireOn;
  document.getElementById('btnWire').classList.toggle('active', wireOn);
  if (rootObj) rootObj.traverse(o => { if (o.isMesh && o.material) o.material.wireframe = wireOn; });
};
window.toggleGrid = () => {
  if (!grid) return;
  grid.visible = !grid.visible;
  document.getElementById('btnGrid').classList.toggle('active', grid.visible);
};

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
(function animate() { requestAnimationFrame(animate); const step = clock.getDelta(); if (mixer) mixer.update(step); controls.update(); renderer.render(scene, camera); })();
</script>
</body>
</html>
"""


def write_html_viewer(glb_path: str | Path, html_path: str | Path | None = None, title: str | None = None) -> Path:
    """Create a self-contained single-file interactive Three.js studio HTML viewer with embedded GLB."""
    glb = Path(glb_path)
    out = Path(html_path) if html_path is not None else glb.with_suffix(".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    b64 = base64.b64encode(glb.read_bytes()).decode("ascii")
    t = title or glb.stem
    html = _VIEWER_TEMPLATE.replace("__TITLE__", t).replace("__GLB_BASE64__", b64)
    out.write_text(html, encoding="utf-8")
    return out
