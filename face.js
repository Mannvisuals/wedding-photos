// Face detection (SCRFD) + recognition (ArcFace) running in the browser with onnxruntime-web.
// Mirrors insightface's Python pipeline so selfie fingerprints match the photo index.

const ARCFACE_DST = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]];
const DET_SIZE = 640;
const STRIDES = [8, 16, 32];

let det = null, rec = null;

async function fetchWithProgress(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Could not load ${url}`);
  const reader = r.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); n += value.length; onBytes(value.length);
  }
  const buf = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf;
}

export async function loadModels(onProgress) {
  const files = [["models/det_500m.onnx", 2524817], ["models/rec_r50_int8.onnx", 43788645]];
  const total = files.reduce((s, f) => s + f[1], 0);
  let got = 0;
  const bufs = await Promise.all(files.map(([u]) =>
    fetchWithProgress(u, n => { got += n; onProgress(Math.min(1, got / total)); })));
  const opt = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  det = await ort.InferenceSession.create(bufs[0], opt);
  rec = await ort.InferenceSession.create(bufs[1], opt);
}

function toTensor(imgData, w, h, mean, std) {
  const d = imgData.data, plane = w * h, out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {           // RGB, NCHW
    out[i] = (d[i * 4] - mean) / std;
    out[plane + i] = (d[i * 4 + 1] - mean) / std;
    out[2 * plane + i] = (d[i * 4 + 2] - mean) / std;
  }
  return new ort.Tensor("float32", out, [1, 3, h, w]);
}

function iou(a, b) {
  const x1 = Math.max(a.box[0], b.box[0]), y1 = Math.max(a.box[1], b.box[1]);
  const x2 = Math.min(a.box[2], b.box[2]), y2 = Math.min(a.box[3], b.box[3]);
  const inter = Math.max(0, x2 - x1 + 1) * Math.max(0, y2 - y1 + 1);
  const area = f => (f.box[2] - f.box[0] + 1) * (f.box[3] - f.box[1] + 1);
  return inter / (area(a) + area(b) - inter);
}

// Returns faces [{box:[x1,y1,x2,y2], kps:[[x,y]x5], score}] in source-image pixels.
export async function detect(source, thresh = 0.5) {
  const W = source.width, H = source.height;
  const scale = Math.min(DET_SIZE / W, DET_SIZE / H);
  const c = new OffscreenCanvas(DET_SIZE, DET_SIZE), g = c.getContext("2d");
  g.fillStyle = "#000"; g.fillRect(0, 0, DET_SIZE, DET_SIZE);
  g.drawImage(source, 0, 0, Math.floor(W * scale), Math.floor(H * scale));
  const input = toTensor(g.getImageData(0, 0, DET_SIZE, DET_SIZE), DET_SIZE, DET_SIZE, 127.5, 128);
  const out = await det.run({ [det.inputNames[0]]: input });
  const o = det.outputNames.map(n => out[n].data);
  const faces = [];
  STRIDES.forEach((s, si) => {
    const scores = o[si], boxes = o[si + 3], kps = o[si + 6], fw = DET_SIZE / s;
    for (let k = 0; k < scores.length; k++) {
      if (scores[k] < thresh) continue;
      const cell = k >> 1, cx = (cell % fw) * s, cy = Math.floor(cell / fw) * s;  // 2 anchors/cell
      const b = [cx - boxes[k * 4] * s, cy - boxes[k * 4 + 1] * s,
                 cx + boxes[k * 4 + 2] * s, cy + boxes[k * 4 + 3] * s].map(v => v / scale);
      const p = [];
      for (let j = 0; j < 5; j++) p.push([(cx + kps[k * 10 + j * 2] * s) / scale,
                                          (cy + kps[k * 10 + j * 2 + 1] * s) / scale]);
      faces.push({ box: b, kps: p, score: scores[k] });
    }
  });
  faces.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const f of faces) if (keep.every(k => iou(k, f) <= 0.4)) keep.push(f);
  return keep;
}

// Least-squares similarity transform mapping src points onto dst points.
function similarity(src, dst) {
  const n = src.length;
  const ms = [0, 0], md = [0, 0];
  for (let i = 0; i < n; i++) { ms[0] += src[i][0] / n; ms[1] += src[i][1] / n; md[0] += dst[i][0] / n; md[1] += dst[i][1] / n; }
  let num1 = 0, num2 = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const x = src[i][0] - ms[0], y = src[i][1] - ms[1], u = dst[i][0] - md[0], v = dst[i][1] - md[1];
    num1 += x * u + y * v; num2 += x * v - y * u; den += x * x + y * y;
  }
  const a = num1 / den, b = num2 / den;
  return { a, b, tx: md[0] - (a * ms[0] - b * ms[1]), ty: md[1] - (b * ms[0] + a * ms[1]) };
}

export async function embed(source, face) {
  const { a, b, tx, ty } = similarity(face.kps, ARCFACE_DST);
  const c = new OffscreenCanvas(112, 112), g = c.getContext("2d");
  g.fillStyle = "#000"; g.fillRect(0, 0, 112, 112);
  g.imageSmoothingQuality = "high";
  g.setTransform(a, b, -b, a, tx, ty);
  g.drawImage(source, 0, 0);
  const input = toTensor(g.getImageData(0, 0, 112, 112), 112, 112, 127.5, 127.5);
  const out = await rec.run({ [rec.inputNames[0]]: input });
  const e = Float32Array.from(out[rec.outputNames[0]].data);
  let norm = 0;
  for (const v of e) norm += v * v;
  norm = Math.sqrt(norm);
  return e.map(v => v / norm);
}
