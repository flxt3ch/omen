// Freisteller im eigenen Prozess: lädt die Laufzeit und das Modell (IS-Net, Apache 2.0) einmal und rechnet Masken. Bilder verlassen das Gerät nicht
importScripts('ort.wasm.min.js');
const PARTS = ['isnet-a.bin', 'isnet-b.bin'], TOTAL = 44217230, STORE = 'omen-cut-1';
let ses = null;
async function model() { // Teile holen, Fortschritt melden, für das nächste Mal ablegen
  const out = new Uint8Array(TOTAL); let at = 0, last = 0, box = null; try { box = await caches.open(STORE); } catch { }
  for (const p of PARTS) { let r = null; try { r = box && await box.match(p); } catch { } const old = !!r; if (!r) { r = await fetch(p); if (!r.ok) throw new Error('netz'); } const a0 = at; if (r.body && !old) { const d = r.body.getReader(); for (; ;) { const { done, value } = await d.read(); if (done) break; if (at + value.length > TOTAL) throw new Error('netz'); out.set(value, at); at += value.length; const q = Math.floor(at / TOTAL * 100); if (q !== last) postMessage({ lade: last = q }); } } else { const b = new Uint8Array(await r.arrayBuffer()); out.set(b, at); at += b.length; } if (box && !old) try { await box.put(p, new Response(out.slice(a0, at))); } catch { } }
  if (at !== TOTAL) { try { await caches.delete(STORE); } catch { } throw new Error('netz'); } return out;
}
async function start() { ort.env.logLevel = 'error'; ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL('.', location.href).href; const b = await model(); postMessage({ lade: 100 }); ses = await ort.InferenceSession.create(b, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', enableCpuMemArena: false, enableMemPattern: false, logSeverityLevel: 3 }); }
onmessage = async e => {
  const { id, px, n } = e.data; try { if (!ses) await start(); postMessage({ rechne: id }); const d = new Uint8ClampedArray(px), N = n * n, x = new Float32Array(N * 3); let mx = 1; for (let i = 0; i < d.length; i++) if ((i & 3) !== 3 && d[i] > mx) mx = d[i];
    const L = new Float32Array(256); for (let i = 0; i < 256; i++) L[i] = Math.pow(Math.min(1, i / mx), .6) - .5; for (let i = 0; i < N; i++) { x[i] = L[d[i * 4]]; x[N + i] = L[d[i * 4 + 1]]; x[2 * N + i] = L[d[i * 4 + 2]]; } // Schatten anheben, sonst verschwinden dunkle Kleider vor dunklem Grund
    const r = await ses.run({ [ses.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, n, n]) }), y = r[ses.outputNames[0]].data; let a = 1e9, b = -1e9; for (let i = 0; i < N; i++) { if (y[i] < a) a = y[i]; if (y[i] > b) b = y[i]; } const m = new Uint8ClampedArray(N); for (let i = 0; i < N; i++) m[i] = (y[i] - a) / Math.max(1e-6, b - a) * 255; postMessage({ id, m: m.buffer, hoch: b }, [m.buffer]);
  } catch (x) { postMessage({ id, err: String(x && x.message || x) }); }
};
