// API wrapper. dev: vite proxy `/api/*` → http://127.0.0.1:5556

const PREFIX = "/api";

async function _json(resp) {
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      if (body.detail) detail = body.detail;
    } catch {}
    throw new Error(`HTTP ${resp.status}: ${detail}`);
  }
  return resp.json();
}

export async function health() {
  return _json(await fetch(`${PREFIX}/health`));
}

export async function browse(path) {
  const url = path
    ? `${PREFIX}/browse?path=${encodeURIComponent(path)}`
    : `${PREFIX}/browse`;
  return _json(await fetch(url));
}

export async function listBgs(dir) {
  return _json(await fetch(`${PREFIX}/list_bgs?dir=${encodeURIComponent(dir)}`));
}

export function loadImageUrl(path) {
  return `${PREFIX}/load_image?path=${encodeURIComponent(path)}`;
}

export async function loadPreset(path) {
  return _json(await fetch(`${PREFIX}/load_preset?path=${encodeURIComponent(path)}`));
}

export async function measurePatches(imagePath, patches) {
  return _json(await fetch(`${PREFIX}/measure_patches`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_path: imagePath, patches }),
  }));
}

export async function savePreset(labelPath, preset) {
  return _json(await fetch(`${PREFIX}/save_preset`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label_path: labelPath, preset }),
  }));
}

export async function histogram(path) {
  return _json(await fetch(`${PREFIX}/histogram?path=${encodeURIComponent(path)}`));
}
