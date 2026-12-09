// Identifies a plant from a photo, entirely in the browser: the same AlexNet model as the Pi,
// converted by export_onnx.py and run with onnxruntime-web. The photo never leaves the device.
(function () {
  "use strict";

  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = 1; // GitHub Pages can't enable the headers multi-threading needs

  const $ = (id) => document.getElementById(id);
  const statusEl = $("status"), progressEl = $("progress"), resultEl = $("result");
  let manifest, species, sessionPromise;

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.classList.toggle("err", !!isError);
  }

  function setProgress(fraction) {
    progressEl.hidden = fraction === null;
    if (fraction !== null) progressEl.firstElementChild.style.width = Math.round(fraction * 100) + "%";
  }

  async function loadInfo() {
    if (!manifest) {
      const [m, s] = await Promise.all([fetch("plant_model.json"), fetch("species.json")]);
      manifest = await m.json();
      species = Object.fromEntries((await s.json()).species.map((sp) => [sp.id, sp]));
    }
  }

  // Downloads the model parts once, keeps them in the browser cache, and joins them.
  async function loadModel() {
    await loadInfo();
    const cache = "caches" in window ? await caches.open("plantid-model-" + manifest.trained) : null;
    const buffers = [];
    let done = 0;
    for (const part of manifest.parts) {
      let resp = cache && (await cache.match(part));
      if (!resp) {
        const net = await fetch(part);
        if (!net.ok) throw new Error("Couldn't download " + part + " (" + net.status + ")");
        const reader = net.body.getReader(), chunks = [];
        for (;;) {
          const { done: end, value } = await reader.read();
          if (end) break;
          chunks.push(value);
          done += value.length;
          setProgress(done / manifest.bytes);
          setStatus("Downloading the model (first time only)... " + Math.round((done / manifest.bytes) * 100) + "%");
        }
        const blob = new Blob(chunks);
        if (cache) await cache.put(part, new Response(blob)).catch(() => {});
        buffers.push(await blob.arrayBuffer());
      } else {
        const buf = await resp.arrayBuffer();
        done += buf.byteLength;
        buffers.push(buf);
      }
    }
    setProgress(null);
    setStatus("Starting the model...");
    const all = new Uint8Array(manifest.bytes);
    let at = 0;
    for (const b of buffers) { all.set(new Uint8Array(b), at); at += b.byteLength; }
    return ort.InferenceSession.create(all, { executionProviders: ["wasm"] });
  }

  function getSession() {
    if (!sessionPromise) sessionPromise = loadModel().catch((e) => { sessionPromise = null; throw e; });
    return sessionPromise;
  }

  // Python's round(): halves go to the even number (58.5 -> 58). torchvision uses it to centre the crop,
  // and being one pixel off changes the answer more than you'd expect.
  const roundHalfEven = (x) => {
    const f = Math.floor(x), d = x - f;
    return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
  };

  // One pass of Pillow's bilinear resize (what torchvision uses on photos): a triangle filter
  // widened by the shrink factor, rounded back to 0-255 after each pass like Pillow does.
  function resamplePass(src, sw, sh, dw, dh, horizontal) {
    const inLen = horizontal ? sw : sh, outLen = horizontal ? dw : dh;
    const scale = inLen / outLen, fscale = Math.max(scale, 1), support = fscale;
    const taps = [];
    for (let o = 0; o < outLen; o++) {
      const center = (o + 0.5) * scale;
      const lo = Math.max(Math.trunc(center - support + 0.5), 0), hi = Math.min(Math.trunc(center + support + 0.5), inLen);
      const ws = [];
      let total = 0;
      for (let x = lo; x < hi; x++) {
        const t = Math.abs((x - center + 0.5) / fscale), wgt = t < 1 ? 1 - t : 0;
        ws.push(wgt); total += wgt;
      }
      taps.push([lo, ws.map((v) => (total ? v / total : 0))]);
    }
    const out = new Uint8ClampedArray(dw * dh * 4);
    for (let y = 0; y < dh; y++) {
      for (let x = 0; x < dw; x++) {
        const [lo, ws] = taps[horizontal ? x : y];
        let r = 0, g = 0, b = 0;
        for (let k = 0; k < ws.length; k++) {
          const i = horizontal ? (y * sw + lo + k) * 4 : ((lo + k) * sw + x) * 4;
          r += src[i] * ws[k]; g += src[i + 1] * ws[k]; b += src[i + 2] * ws[k];
        }
        const o = (y * dw + x) * 4;
        out[o] = Math.round(r); out[o + 1] = Math.round(g); out[o + 2] = Math.round(b); out[o + 3] = 255;
      }
    }
    return out;
  }

  // Matches torchvision's eval transform: shorter side to 256, center crop 224, ImageNet normalisation.
  function toTensor(img) {
    const { resize, size, mean, std } = manifest;
    let w = img.width, h = img.height;
    // A 12-megapixel phone photo is shrunk to 1024 px first so the exact resize below stays quick
    // and light on memory; the training photos were already this small.
    const pre = Math.min(1, 1024 / Math.max(w, h));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(w * pre); canvas.height = Math.round(h * pre);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    w = canvas.width; h = canvas.height;
    // torchvision: the short side becomes 256 and the long side is truncated, not rounded.
    const tw = w <= h ? resize : Math.floor((resize * w) / h), th = h <= w ? resize : Math.floor((resize * h) / w);
    const src = ctx.getImageData(0, 0, w, h).data;
    const wide = resamplePass(src, w, h, tw, h, true);
    const px = resamplePass(wide, tw, h, tw, th, false);
    const left = roundHalfEven((tw - size) / 2), top = roundHalfEven((th - size) / 2);
    const plane = size * size, data = new Float32Array(3 * plane);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = ((top + y) * tw + left + x) * 4, j = y * size + x;
        for (let c = 0; c < 3; c++) data[c * plane + j] = (px[i + c] / 255 - mean[c]) / std[c];
      }
    }
    return new ort.Tensor("float32", data, [1, 3, size, size]);
  }

  async function classify(img) {
    const session = await getSession();
    const out = await session.run({ [manifest.input]: toTensor(img) });
    const logits = out[manifest.output].data;
    const max = Math.max(...logits);
    const exps = Array.from(logits, (v) => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e, i) => [manifest.classes[i], e / sum]).sort((a, b) => b[1] - a[1]).slice(0, manifest.top_k);
  }

  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);
  const pct = (p) => Math.round(p * 100) + "%";
  const label = (id) => (species[id] ? species[id].common : id === "other" ? "a plant not on the list" : id);

  // Same wording as identify.py on the Pi.
  function render(preds, photoUrl) {
    const [[best, conf], ...rest] = preds;
    const sp = species[best];
    let head, rows = "";
    if (best === "other") {
      head = '<div class="verdict other">NOT ON THE LIST · ' + pct(conf) + "</div>" +
        "<p>Doesn't look like any of the 25 plants this knows. It may still be native or invasive.</p>";
    } else if (conf < manifest.min_confidence) {
      head = '<div class="verdict unsure">UNSURE</div>' +
        "<p>Best guess: " + esc(sp.common) + " (" + sp.status + ", " + pct(conf) + "). " +
        "Get closer, fill the frame with leaves, or try better light.</p>";
    } else {
      head = '<div class="verdict ' + sp.status + '">' + sp.status.toUpperCase() + " · " + pct(conf) + "</div>" +
        '<div class="name">' + esc(sp.common) + "</div>" +
        '<div class="sci">' + esc(sp.scientific) + (sp.fisc ? " · FISC Category " + sp.fisc : "") + "</div>";
      rows += '<div class="row"><b>How to check</b>' + esc(sp.id_tips) + "</div>";
      if (sp.status === "invasive") {
        rows += '<div class="row"><b>Next step</b>Confirm the ID, then report it at ' +
          '<a href="https://www.eddmaps.org/florida/">EDDMapS Florida</a> or ask UF/IFAS Broward County Extension how to remove it safely.</div>';
      }
    }
    if (sp && sp.lookalike && species[sp.lookalike]) {
      const o = species[sp.lookalike];
      rows += '<div class="row"><b>Lookalike</b>' + esc(o.common) + " (" + o.status + "). " + esc(o.id_tips) + "</div>";
    }
    if (rest.length) {
      rows += '<div class="row"><b>Also possible</b>' + rest.map(([c, p]) => esc(label(c)) + " " + pct(p)).join(", ") + "</div>";
    }
    resultEl.innerHTML = '<div class="card">' + head + rows + '<img alt="Your photo" src="' + photoUrl + '"></div>';
  }

  function loadImg(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("unreadable"));
      img.src = url;
    });
  }

  // Decodes the photo upright, without the browser's colour adjustments (the training photos had none).
  // Falls back to a plain <img> in browsers that don't support those options.
  async function loadImage(url) {
    if ("createImageBitmap" in window) {
      try {
        const blob = await (await fetch(url)).blob();
        return await createImageBitmap(blob, { imageOrientation: "from-image", colorSpaceConversion: "none" });
      } catch (e) { /* fall through */ }
    }
    return loadImg(url);
  }

  async function checkUrl(url) {
    const img = await loadImage(url);
    return classify(img);
  }

  // --- Choosing a photo: camera, photo library / files, or drag and drop ---------------------------

  const picker = $("picker"), pickerTitle = $("picker-title"), drop = $("drop");
  const previewBox = $("preview-box"), preview = $("preview"), goBtn = $("go");
  const pickerHome = picker.parentNode, pickerNext = picker.nextSibling;
  let chosenUrl = null;

  function unreadableMessage(file) {
    const heic = /hei[cf]/i.test(file.type) || /\.hei[cf]$/i.test(file.name);
    return heic
      ? "This browser can't open iPhone HEIC photos. Open this page in Safari, take a screenshot of the photo and upload that, " +
        "or set Settings > Camera > Formats to \"Most Compatible\" on the iPhone."
      : "Couldn't open that file as a photo. Try a JPG or PNG photo, or a screenshot of it.";
  }

  // Shows the chosen photo and waits for "Identify this plant"; starts loading the model meanwhile.
  function choose(file) {
    if (!file) return;
    if (file.type && !file.type.startsWith("image/") && !/\.hei[cf]$/i.test(file.name)) {
      setStatus("That isn't a photo. Choose a JPG, PNG or phone photo.", true);
      return;
    }
    if (chosenUrl) URL.revokeObjectURL(chosenUrl);
    chosenUrl = URL.createObjectURL(file);
    resultEl.innerHTML = "";
    setStatus("");
    pickerHome.insertBefore(picker, pickerNext);
    pickerTitle.textContent = "Choose a different photo";
    preview.onload = () => {
      previewBox.hidden = false;
      goBtn.disabled = false;
      previewBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
    };
    preview.onerror = () => {
      previewBox.hidden = true;
      setStatus(unreadableMessage(file), true);
    };
    preview.src = chosenUrl;
    // Download the model while the person looks at the preview; clear the loading message once it's ready.
    getSession().then(() => {
      if (/^(Downloading|Starting)/.test(statusEl.textContent)) setStatus("");
    }).catch(() => {});
  }

  async function identify() {
    goBtn.disabled = true;
    try {
      setStatus("Getting ready...");
      const preds = await classify(await loadImage(chosenUrl));
      setStatus("");
      previewBox.hidden = true;
      render(preds, chosenUrl);
      chosenUrl = null; // the result card shows it now
      pickerTitle.textContent = "Check another plant";
      resultEl.after(picker);
      resultEl.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
      setProgress(null);
      setStatus(e.message === "unreadable" ? "Couldn't read that photo. Try a different one." :
        (e.message || "Something went wrong. Try again."), true);
      goBtn.disabled = false;
    }
  }

  for (const id of ["camera", "upload"]) {
    const inp = $(id);
    inp.addEventListener("change", () => {
      choose(inp.files && inp.files[0]);
      inp.value = ""; // so picking the same photo again still counts as a change
    });
  }
  goBtn.addEventListener("click", identify);

  // Drag and drop, mostly for computers: anywhere on the page works, the box lights up.
  let dragDepth = 0;
  document.addEventListener("dragenter", (e) => {
    if (![...(e.dataTransfer?.types || [])].includes("Files")) return;
    e.preventDefault();
    dragDepth++;
    drop.classList.add("over");
  });
  document.addEventListener("dragleave", () => {
    if (--dragDepth <= 0) { dragDepth = 0; drop.classList.remove("over"); }
  });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    drop.classList.remove("over");
    choose(e.dataTransfer?.files?.[0]);
  });

  // For testing from the browser console: await plantId.checkUrl("photo.jpg"), or
  // plantId.tensorFor("photo.jpg") to compare the prepared image with torchvision's eval_tf.
  window.plantId = { checkUrl, tensorFor: async (url) => { await loadInfo(); return toTensor(await loadImage(url)).data; } };
})();
