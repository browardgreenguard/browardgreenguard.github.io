"""Identify plants from your phone: a small web page instead of a webcam.

Run it on the Pi (or the laptop), then open the address it prints in your phone's browser
while the phone is on the same Wi-Fi. Take a photo or pick one from your gallery, and the
page says whether the plant is native or invasive, which species it most likely is, and
how to double-check.

    python web_app.py                  # http://plantid.local:8000 on the Pi
    python web_app.py --port 8080

Each upload is saved to data/history/ and logged to data/log.csv, like identify.py.
Uses only Python's built-in web server, so nothing extra to install.
"""
import argparse
import base64
import html
import io
import os
import socket
import threading
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageOps

import config
from identify import describe, log
from model import PlantClassifier

MAX_UPLOAD = 25 * 1024 * 1024  # phone photos are a few MB

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Broward Green Guard</title>
<style>
  :root {{ --bg:#f6f7f2; --card:#fff; --ink:#1f2a1f; --muted:#5d6b5d; --line:#dfe5da;
          --native:#2e7d32; --invasive:#c62828; --unsure:#8a6d00; --other:#546e7a; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#121712; --card:#1b221b; --ink:#e7eee6; --muted:#a3b1a2; --line:#2c372c;
            --native:#66bb6a; --invasive:#ef5350; --unsure:#d4b03c; --other:#90a4ae; }} }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
  main {{ max-width:560px; margin:0 auto; padding:20px 16px 40px; }}
  h1 {{ font-size:1.4rem; margin:0 0 4px; }}
  p.sub {{ color:var(--muted); margin:0 0 20px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px; margin-bottom:16px; }}
  label.pick {{ display:block; text-align:center; padding:18px; border:2px dashed var(--line);
               border-radius:12px; cursor:pointer; font-weight:600; }}
  input[type=file] {{ display:none; }}
  button {{ width:100%; margin-top:12px; padding:14px; font-size:1rem; font-weight:600; border:0;
           border-radius:12px; background:var(--native); color:#fff; cursor:pointer; }}
  button:disabled {{ opacity:.5; }}
  #preview, .photo {{ display:block; width:100%; max-height:320px; object-fit:contain;
                     border-radius:10px; margin-top:12px; }}
  .verdict {{ font-size:1.5rem; font-weight:800; letter-spacing:.02em; }}
  .NATIVE {{ color:var(--native); }} .INVASIVE {{ color:var(--invasive); }}
  .UNSURE {{ color:var(--unsure); }} .OTHER {{ color:var(--other); }}
  .name {{ font-size:1.15rem; font-weight:700; margin-top:2px; }}
  .sci {{ color:var(--muted); font-style:italic; }}
  .tip {{ margin-top:10px; }}
  .tip b {{ display:block; font-size:.85rem; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
  .err {{ color:var(--invasive); font-weight:600; }}
  .note {{ color:var(--muted); font-size:.9rem; }}
</style></head>
<body><main>
<h1>Broward Green Guard</h1>
<p class="sub">Native or invasive? Take a photo of the leaves (and flowers or berries if it has them).</p>
{result}
<form class="card" method="post" action="/" enctype="multipart/form-data">
  <label class="pick" for="photo">Take or choose a photo</label>
  <input id="photo" name="photo" type="file" accept="image/*" required>
  <img id="preview" alt="" hidden>
  <button id="go" type="submit" disabled>Identify</button>
</form>
<p class="note">Fill the frame with leaves, in daylight. It's a helper, not an authority:
confirm an ID before removing anything. UF/IFAS Broward County Extension can confirm IDs.</p>
</main>
<script>
  const f = document.getElementById('photo'), p = document.getElementById('preview'), b = document.getElementById('go');
  f.addEventListener('change', () => {{
    if (!f.files.length) return;
    p.src = URL.createObjectURL(f.files[0]); p.hidden = false; b.disabled = false;
  }});
  document.querySelector('form').addEventListener('submit', () => {{ b.disabled = true; b.textContent = 'Identifying...'; }});
</script>
</body></html>"""


def result_card(img, preds, species, verdict, text):
    """The answer at the top of the page, built from the same text identify.py prints."""
    best, conf = preds[0]
    sp = species.get(best, {})
    thumb = img.copy()
    thumb.thumbnail((800, 800))
    buf = io.BytesIO()
    thumb.save(buf, "JPEG", quality=80)
    photo = base64.b64encode(buf.getvalue()).decode()
    lines = text.split("\n")
    if verdict in ("NATIVE", "INVASIVE"):
        head = (f'<div class="verdict {verdict}">{verdict} &middot; {conf:.0%}</div>'
                f'<div class="name">{html.escape(sp["common"])}</div>'
                f'<div class="sci">{html.escape(sp["scientific"])}'
                + (f' &middot; FISC Category {sp["fisc"]}' if sp.get("fisc") else "") + "</div>")
    else:
        head = f'<div class="verdict {verdict}">{verdict}</div><div>{html.escape(lines[0].split("  ", 1)[-1])}</div>'
    tips = ""
    for line in lines[1:]:
        label, _, body = line.strip().partition(": ")
        tips += f'<div class="tip"><b>{html.escape(label)}</b>{html.escape(body)}</div>'
    return f'<div class="card">{head}{tips}<img class="photo" src="data:image/jpeg;base64,{photo}" alt="your photo"></div>'


def make_handler(clf, cfg, species, lock, save):
    mc = cfg["model"]

    class Handler(BaseHTTPRequestHandler):
        def send_page(self, result="", status=200):
            body = PAGE.format(result=result).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            self.send_page()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_UPLOAD:
                self.send_page('<div class="card err">That photo is too big (25 MB at most).</div>', 413)
                return
            raw = self.rfile.read(length)
            msg = BytesParser(policy=email_policy).parsebytes(
                b"Content-Type: " + self.headers.get("Content-Type", "").encode() + b"\r\n\r\n" + raw)
            data = None
            for part in msg.iter_parts() if msg.is_multipart() else []:
                if part.get_param("name", header="content-disposition") == "photo":
                    data = part.get_payload(decode=True)
            if not data:
                self.send_page('<div class="card err">No photo came through. Try again.</div>', 400)
                return
            try:
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
            except Exception:
                self.send_page('<div class="card err">Couldn\'t read that photo. On an iPhone, set '
                               'Settings &gt; Camera &gt; Formats to "Most Compatible" (JPEG), or send a screenshot.</div>', 400)
                return
            with lock:  # one prediction at a time keeps memory use low on the Pi
                preds = clf.predict(img, mc["top_k"])
                verdict, text = describe(preds, species, mc["min_confidence"])
                if save:
                    log(cfg, img, preds, species, verdict)
            print(f"{self.client_address[0]}: {text.splitlines()[0]}", flush=True)
            self.send_page(result_card(img, preds, species, verdict, text))

        def log_message(self, *args):
            pass  # keep the console for results only

    return Handler


def local_addresses():
    addrs = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no traffic is sent; this just picks the Wi-Fi address
        addrs.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(addrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0", help="127.0.0.1 = only this computer can open it")
    ap.add_argument("--no-log", action="store_true", help="don't save uploaded photos to data/history/")
    args = ap.parse_args()
    cfg = config.load()
    species = config.load_species(cfg)
    weights = config.path(cfg["model"]["weights_path"])
    if not os.path.exists(weights):
        raise SystemExit(f"No model at {weights}. Run train.py first (or copy the .pt file here).")
    clf = PlantClassifier(weights)
    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(clf, cfg, species, threading.Lock(), not args.no_log))
    print("Plant ID is running. On your phone (same Wi-Fi), open:")
    print(f"  http://{socket.gethostname()}.local:{args.port}")
    for a in local_addresses():
        print(f"  http://{a}:{args.port}")
    print("Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
