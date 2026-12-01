import { loadModels, detect, embed } from "./face.js";

const $ = id => document.getElementById(id);
const EVENT_ORDER = ["Engagement", "Jaago", "Mehandi", "Wedding", "Reception"];
const ZIP_BATCH = 40;

let key = null, meta = null, centroids = null, modelsReady = null;
const cellCache = new Map();
let results = [], maybe = [], shown = [];

// ---------- crypto: everything in data/ is AES-GCM encrypted with a key from the access code
const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));

async function deriveKey(code) {
  const { salt, iterations } = await (await fetch("data/salt.json")).json();
  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(code.trim().toLowerCase()),
                                             "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey({ name: "PBKDF2", salt: b64(salt), iterations, hash: "SHA-256" },
                                 base, { name: "AES-GCM", length: 256 }, false, ["decrypt"]);
}

async function fetchDecrypt(url) {
  const buf = new Uint8Array(await (await fetch(url)).arrayBuffer());
  return new Uint8Array(await crypto.subtle.decrypt({ name: "AES-GCM", iv: buf.slice(0, 12) }, key, buf.slice(12)));
}

async function unlock(code) {
  key = await deriveKey(code);
  try {
    meta = JSON.parse(new TextDecoder().decode(await fetchDecrypt("data/meta.bin")));
  } catch { key = null; throw new Error("That code isn't right. Check the invite and try again."); }
  centroids = new Float32Array(b64(meta.centroids).buffer);
}

// ---------- search
async function getCell(j) {
  if (!cellCache.has(j)) cellCache.set(j, fetchDecrypt(`data/cells/${j}.bin`).then(b => {
    const n = new DataView(b.buffer).getUint32(0, true);
    return { n, photo: new Uint32Array(b.buffer.slice(4, 4 + 4 * n)), emb: new Int8Array(b.buffer, 4 + 4 * n, n * 512) };
  }));
  return cellCache.get(j);
}

function nearestCells(q, k) {
  const s = [];
  for (let j = 0; j < meta.nlist; j++) {
    let d = 0;
    for (let i = 0; i < 512; i++) d += q[i] * centroids[j * 512 + i];
    s.push([d, j]);
  }
  return s.sort((a, b) => b[0] - a[0]).slice(0, k).map(x => x[1]);
}

async function scoreAll(q) {
  const cells = await Promise.all(nearestCells(q, meta.nprobe).map(getCell));
  const hits = [];
  for (const c of cells) for (let f = 0; f < c.n; f++) {
    let d = 0;
    const o = f * 512;
    for (let i = 0; i < 512; i++) d += q[i] * c.emb[o + i];
    hits.push({ score: d * meta.scale, photo: c.photo[f], emb: c.emb.subarray(o, o + 512) });
  }
  return hits;
}

async function search(q) {
  const T = meta.threshold;
  let hits = await scoreAll(q);
  // Query expansion: blend the selfie with its most confident matches to catch
  // photos taken from other angles / lighting.
  const strong = hits.filter(h => h.score >= T + 0.15).sort((a, b) => b.score - a.score).slice(0, 5);
  if (strong.length >= 2) {
    const q2 = Float32Array.from(q);
    for (const h of strong) for (let i = 0; i < 512; i++) q2[i] += h.emb[i] * meta.scale / strong.length;
    const n = Math.hypot(...q2);
    for (let i = 0; i < 512; i++) q2[i] /= n;
    hits = hits.concat(await scoreAll(q2));
  }
  const M = meta.maybe ?? T;  // weaker matches shown separately as "Might be you"
  const best = new Map();
  for (const h of hits) if (h.score >= M && h.score > (best.get(h.photo) ?? 0)) best.set(h.photo, h.score);
  const ids = [...best.keys()].sort((a, b) => a - b);  // photos are pre-sorted by event
  return { sure: ids.filter(i => best.get(i) >= T).map(i => meta.photos[i]),
           maybe: ids.filter(i => best.get(i) < T).map(i => meta.photos[i]) };
}

// ---------- remember the face on this phone (never sent anywhere)
const FACE_KEY = "wedding-face";
function saveFace(q, avatar) {
  try {
    const b = new Uint8Array(Float32Array.from(q).buffer);
    let bin = ""; for (const x of b) bin += String.fromCharCode(x);
    localStorage.setItem(FACE_KEY, JSON.stringify({ q: btoa(bin), avatar }));
  } catch {}
}
function loadFace() {
  try {
    const f = JSON.parse(localStorage.getItem(FACE_KEY));
    if (!f?.q) return null;
    return { q: new Float32Array(Uint8Array.from(atob(f.q), c => c.charCodeAt(0)).buffer), avatar: f.avatar };
  } catch { return null; }
}
function forgetFace() {
  try { localStorage.removeItem(FACE_KEY); } catch {}
  results = []; maybe = []; $("results").hidden = true; $("preview").hidden = true;
  $("forget").hidden = true; $("pick-label").textContent = "📷 Take a selfie";
  setStatus("Done. Your face is no longer saved on this phone.");
  if (!modelsReady) startModels();
}
function faceAvatar(img, face) {  // small round-photo thumbnail for "welcome back"
  const [x1, y1, x2, y2] = face.box, m = (x2 - x1) * 0.35, s = Math.max(x2 - x1, y2 - y1) + 2 * m;
  const c = document.createElement("canvas"); c.width = c.height = 96;
  c.getContext("2d").drawImage(img, (x1 + x2) / 2 - s / 2, (y1 + y2) / 2 - s / 2, s, s, 0, 0, 96, 96);
  return c.toDataURL("image/jpeg", 0.8);
}

async function showResultsFor(q) {
  setStatus("Searching all the photos…");
  ({ sure: results, maybe } = await search(q));
  render();
}

// ---------- UI
const thumb = id => `https://lh3.googleusercontent.com/d/${id}=s500`;
const large = id => `https://lh3.googleusercontent.com/d/${id}=s2000`;
const full = id => `https://lh3.googleusercontent.com/d/${id}=s3000`;  // ~2 MB, print quality
const original = id => `https://drive.usercontent.google.com/download?id=${id}&export=download`;

function setStatus(t) { $("status").textContent = t; }

function showStep(s) {
  for (const id of ["step-code", "step-selfie"]) $(id).hidden = id !== s;
}

async function onCode(e) {
  e?.preventDefault();
  const code = $("code").value;
  if (!code.trim()) return;
  $("code-btn").disabled = true; $("code-err").textContent = "";
  try {
    await unlock(code);
    try { localStorage.setItem("wedding-code", code); } catch {}
    showStep("step-selfie");
    const saved = loadFace();
    if (saved) {
      if (saved.avatar) { $("preview").src = saved.avatar; $("preview").hidden = false; }
      $("forget").hidden = false; $("pick-label").textContent = "📷 Take a new selfie";
      await showResultsFor(saved.q);
      setStatus(results.length || maybe.length ? "Welcome back! Here are your photos." : "");
    } else if (!modelsReady) startModels();
  } catch (err) { $("code-err").textContent = err.message; }
  $("code-btn").disabled = false;
}

async function loadBitmap(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  const s = Math.min(1, 1600 / Math.max(bmp.width, bmp.height));
  if (s === 1) return bmp;
  const c = new OffscreenCanvas(Math.round(bmp.width * s), Math.round(bmp.height * s));
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  return c;
}

async function onSelfie(e) {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  $("preview").src = URL.createObjectURL(file); $("preview").hidden = false;
  $("results").hidden = true; $("pick").classList.add("busy");
  try {
    if (!modelsReady) startModels();
    setStatus("Getting ready…");
    await modelsReady;
    setStatus("Looking at your selfie…");
    const img = await loadBitmap(file);
    const faces = await detect(img, 0.55);
    if (!faces.length) throw new Error("We couldn't see a face. Try again facing the camera in good light.");
    // The selfie-taker is usually the biggest, clearest face; weight by confidence
    // so a large low-confidence false detection doesn't win.
    const rank = f => (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]) * f.score ** 2;
    const face = faces.reduce((a, b) => (rank(b) > rank(a) ? b : a));
    const q = await embed(img, face);
    if ($("remember").checked) { saveFace(q, faceAvatar(img, face)); $("forget").hidden = false; }
    await showResultsFor(q);
    setStatus(results.length || maybe.length ? "" : "We couldn't find you yet. Try another selfie: face the light, no sunglasses.");
  } catch (err) { setStatus(err.message || "Something went wrong, please try again."); console.error(err); }
  $("pick-label").textContent = "📷 Try another selfie";
  $("pick").classList.remove("busy");
}

function grouped(list) {
  const groups = new Map();
  for (const p of list) {
    const ev = p[2].split("/")[0] || "Photos";
    if (!groups.has(ev)) groups.set(ev, []);
    groups.get(ev).push(p);
  }
  return [...groups.entries()].sort((a, b) =>
    (EVENT_ORDER.indexOf(a[0]) + 1 || 99) - (EVENT_ORDER.indexOf(b[0]) + 1 || 99));
}

const tile = p => `<img loading="lazy" referrerpolicy="no-referrer" src="${thumb(p[0])}" data-id="${p[0]}" alt="">`;

function render() {
  const sure = grouped(results), weak = grouped(maybe);
  shown = [...sure.flatMap(g => g[1]), ...weak.flatMap(g => g[1])];  // lightbox order = page order
  $("count").textContent = results.length
    ? `We found you in ${results.length} photo${results.length === 1 ? "" : "s"}`
    : "No sure matches, but these might be you";
  $("grid").innerHTML = sure.map(([ev, list]) => `
    <h2>${ev} <span>${list.length}</span></h2>
    <div class="grid">${list.map(tile).join("")}</div>`).join("") + (maybe.length ? `
    <details class="maybe" ${results.length ? "" : "open"}>
      <summary>Might be you <span>${maybe.length} more photo${maybe.length === 1 ? "" : "s"} (blurry or side-on, less sure)</span></summary>
      ${weak.map(([ev, list]) => `<h3>${ev} <span>${list.length}</span></h3><div class="grid">${list.map(tile).join("")}</div>`).join("")}
    </details>` : "");
  const batches = Math.ceil(results.length / ZIP_BATCH);
  $("zips").innerHTML = Array.from({ length: batches }, (_, i) =>
    `<button class="btn secondary" data-batch="${i}">Download ${batches > 1 ? `part ${i + 1} of ${batches}` : "all"}</button>`).join("");
  $("zips").hidden = results.length === 0;
  $("results").hidden = results.length + maybe.length === 0;
}

let lbIndex = 0;
function openLightbox(i) {
  lbIndex = (i + shown.length) % shown.length;
  const id = shown[lbIndex][0];
  $("lbimg").src = large(id);
  $("lbdl").href = original(id);
  $("lbdrive").href = `https://drive.google.com/file/d/${id}/view`;
  $("lb").hidden = false;
}

// ---------- zip (store-only, no compression: JPEGs don't shrink)
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(b) { let c = ~0; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8); return ~c >>> 0; }

function makeZip(files) {
  const parts = [], central = [];
  let offset = 0;
  for (const { name, data } of files) {
    const nm = new TextEncoder().encode(name), crc = crc32(data);
    const h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true);
    h.setUint32(14, crc, true); h.setUint32(18, data.length, true); h.setUint32(22, data.length, true);
    h.setUint16(26, nm.length, true);
    parts.push(h, nm, data);
    const c = new DataView(new ArrayBuffer(46));
    c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true); c.setUint16(8, 0x0800, true);
    c.setUint32(16, crc, true); c.setUint32(20, data.length, true); c.setUint32(24, data.length, true);
    c.setUint16(28, nm.length, true); c.setUint32(42, offset, true);
    central.push(c, nm);
    offset += 30 + nm.length + data.length;
  }
  const size = central.reduce((s, p) => s + p.byteLength, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, size, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end], { type: "application/zip" });
}

async function downloadBatch(btn, i) {
  const items = results.slice(i * ZIP_BATCH, (i + 1) * ZIP_BATCH);
  const label = btn.textContent;
  btn.disabled = true;
  const files = [];
  let done = 0;
  const queue = items.map((p, k) => [p, k]);
  const worker = async () => {
    for (let job; (job = queue.shift());) {
      const [p, k] = job;
      try {
        const r = await fetch(full(p[0]), { referrerPolicy: "no-referrer" });
        if (r.ok) files[k] = { name: `${p[2].replace(/\//g, " - ")} - ${p[1]}`, data: new Uint8Array(await r.arrayBuffer()) };
      } catch {}
      btn.textContent = `Preparing ${++done}/${items.length}…`;
    }
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
  const blob = makeZip(files.filter(Boolean));
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(blob), download: `wedding-photos${i ? `-part${i + 1}` : ""}.zip` });
  a.click();
  btn.textContent = label; btn.disabled = false;
}

// ---------- boot
function startModels() {
  modelsReady = loadModels(p => {
    if (p < 1) setStatus(`Getting ready… ${Math.round(p * 100)}%`);
  });
  modelsReady.catch(() => { modelsReady = null; });
}

$("code-form").onsubmit = onCode;
$("file").onchange = onSelfie;
$("grid").onclick = e => {
  const id = e.target.dataset?.id;
  if (id) openLightbox(shown.findIndex(p => p[0] === id));
};
$("zips").onclick = e => { const b = e.target.closest("button"); if (b) downloadBatch(b, +b.dataset.batch); };
$("lbclose").onclick = () => ($("lb").hidden = true);
$("lbprev").onclick = () => openLightbox(lbIndex - 1);
$("lbnext").onclick = () => openLightbox(lbIndex + 1);
$("lb").onclick = e => { if (e.target.id === "lb" || e.target.id === "lbimg-wrap") $("lb").hidden = true; };
document.addEventListener("keydown", e => {
  if ($("lb").hidden) return;
  if (e.key === "Escape") $("lb").hidden = true;
  if (e.key === "ArrowLeft") openLightbox(lbIndex - 1);
  if (e.key === "ArrowRight") openLightbox(lbIndex + 1);
});
let touchX = null;
$("lb").addEventListener("touchstart", e => (touchX = e.touches[0].clientX), { passive: true });
$("lb").addEventListener("touchend", e => {
  if (touchX === null) return;
  const dx = e.changedTouches[0].clientX - touchX;
  if (Math.abs(dx) > 50) openLightbox(lbIndex + (dx < 0 ? 1 : -1));
  touchX = null;
});

if (!loadFace()) startModels();  // returning visitors don't need the model at all
$("forget").onclick = forgetFace;
let saved = null;
try { saved = localStorage.getItem("wedding-code"); } catch {}
const fromUrl = new URLSearchParams(location.search).get("code");
if (fromUrl || saved) { $("code").value = fromUrl || saved; onCode(); }
