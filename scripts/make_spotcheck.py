"""Make a blind spot-check for one animal on the long run.

  python scripts/make_spotcheck.py --animal 3

Writes out/spotcheck/:
  check.html            open in a browser; answer 40 frames; click "Download my answers"
  images/sample_NN.jpg  big frame t, small frames t-3 s and t+3 s, tool boxes drawn, no tool labels
  key_hidden.csv        what the tool said for each sample. Do not open it before you answer.

30 frames are random from the whole video. 10 are rows the tool matched at a long
distance (reassigned_far), because those are the ones to trust least. The order is shuffled,
so the page does not say which is which.
"""
import argparse
import csv
import json
import os
import random

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tracks", default="out/long/all_tracks.csv")
ap.add_argument("--states", default="out/long/states.csv")
ap.add_argument("--zones", default="data/zones.json")
ap.add_argument("--frames-root", default="data/long")
ap.add_argument("--out-dir", default="out/spotcheck")
ap.add_argument("--animal", type=int, default=3)
ap.add_argument("--n-random", type=int, default=30)
ap.add_argument("--n-far", type=int, default=10)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--offset", type=int, default=3, help="frames before and after for the small views")
a = ap.parse_args()
os.makedirs(os.path.join(a.out_dir, "images"), exist_ok=True)

where, boxes = {}, {}          # frame -> (segment, segment_frame); animal -> frame -> row
for r in csv.DictReader(open(a.tracks)):
    f = int(r["frame"])
    where[f] = (r["segment"], int(r["segment_frame"]))
    if r["x0"] != "":
        boxes.setdefault(int(r["animal_id"]), {})[f] = (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
    if int(r["animal_id"]) == a.animal:
        boxes.setdefault("status", {})[f] = r["position_status"]
tool = {}
for r in csv.DictReader(open(a.states)):
    if int(r["animal_id"]) == a.animal:
        tool[int(r["frame"])] = (r["state"], r["zone"], r["measured"] == "True")
zones = json.load(open(a.zones))
N = max(where)

rng = random.Random(a.seed)
ok = [f for f in range(1 + a.offset, N - a.offset + 1) if f in tool]
far = [f for f in ok if boxes["status"].get(f) == "reassigned_far"]
far_pick = rng.sample(far, min(a.n_far, len(far)))
rest = [f for f in ok if f not in far_pick]
rand_pick = rng.sample(rest, a.n_random)
picks = [(f, "random") for f in rand_pick] + [(f, "far") for f in far_pick]
rng.shuffle(picks)

ORANGE, GREEN = (0, 94, 213), (0, 158, 115)   # BGR


def load(f):
    seg, sf = where[f]
    return cv2.imread(os.path.join(a.frames_root, seg, f"{sf:05d}.jpg"))


def draw(img, f, big):
    s = img.shape[1] / 1920.0
    for aid, col in ((1, GREEN), (a.animal, ORANGE)):
        b = boxes.get(aid, {}).get(f)
        if b:
            p0, p1 = (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s))
            cv2.rectangle(img, p0, p1, col, 3 if aid == a.animal else 2)
            cv2.putText(img, f"ID {aid}", (p0[0], max(p0[1] - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if big else 0.5, col, 2)
    if big:
        for name, poly in zones.items():
            pts = (np.array(poly) * s).astype(np.int32)
            cv2.polylines(img, [pts], True, (255, 255, 255), 1)
            cv2.putText(img, name.replace("lamp_", "lamp ").replace("_", " "), (pts[:, 0].min(), pts[:, 1].min() - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


key = [["sample", "frame", "segment", "stratum", "tool_state", "tool_zone", "tool_seen", "position_status", "has_box"]]
cards = []
for n, (f, stratum) in enumerate(picks, 1):
    big = draw(cv2.resize(load(f), (1280, 720)), f, True)
    cv2.putText(big, f"frame at {f - 1} s", (12, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    small = []
    for g, lab in ((f - a.offset, f"{a.offset} s earlier"), (f + a.offset, f"{a.offset} s later")):
        im = draw(cv2.resize(load(g), (640, 360)), g, False)
        cv2.putText(im, lab, (8, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        small.append(im)
    canvas = np.hstack([big, np.vstack(small)])
    cv2.imwrite(os.path.join(a.out_dir, "images", f"sample_{n:02d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    st, zn, seen = tool[f]
    key.append([n, f, where[f][0], stratum, st, zn if seen else "hidden", seen, boxes["status"].get(f, ""), f in boxes.get(a.animal, {})])
    cards.append(n)
with open(os.path.join(a.out_dir, "key_hidden.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows(key)

Q1 = ["Box is on it", "Box is on another tortoise", "Box is on something else", "No box, and I cannot see it", "No box, but I can see it"]
Q2 = ["lamp_left", "lamp_right", "outside", "hidden"]
Q3 = ["walking", "still", "cannot see it"]


def sel(name, opts):
    o = "".join(f'<option value="{x}">{x}</option>' for x in opts)
    return f'<select name="{name}"><option value="">choose</option>{o}</select>'


html = ["""<!doctype html><html><head><meta charset="utf-8"><title>Spot-check</title>
<style>body{font-family:system-ui,sans-serif;max-width:1000px;margin:20px auto;padding:0 16px;color:#222}
.card{border:1px solid #ccc;border-radius:8px;padding:12px;margin:18px 0}.card img{width:100%}
.q{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:8px}label{font-size:14px;display:block}
select{width:100%;padding:6px;font-size:14px}#bar{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #ccc}
button{font-size:15px;padding:8px 14px}.done{border-color:#009E73}</style></head><body>
<div id="bar"><b>Spot-check of animal __A__</b> &nbsp; <span id="count">0</span> / __N__ answered
&nbsp; <button onclick="dl()">Download my answers</button></div>
<p>Orange box = the tool's ID __A__ (the walker). Green box = ID 1. White outlines = lamp zones. Big picture is the moment;
the two small pictures are 3 seconds earlier and later. Answer from what you see, not from what the box says.
Please do not leave any blank. Choose "cannot see it" if you really cannot.</p>""".replace("__A__", str(a.animal)).replace("__N__", str(len(cards)))]
for n in cards:
    html.append(f'<div class="card" id="c{n}"><b>Sample {n}</b><img src="images/sample_{n:02d}.jpg" loading="lazy"><div class="q">'
                f'<label>1. The walker tortoise: {sel(f"q1_{n}", Q1)}</label>'
                f'<label>2. Which zone is the walker in? {sel(f"q2_{n}", Q2)}</label>'
                f'<label>3. Walker around this moment: {sel(f"q3_{n}", Q3)}</label></div></div>')
html.append("""<script>
const N=__N__;
function upd(){let c=0;for(let n=1;n<=N;n++){const ok=['q1_','q2_','q3_'].every(p=>document.getElementsByName(p+n)[0].value!=='');
document.getElementById('c'+n).classList.toggle('done',ok);if(ok)c++;}document.getElementById('count').textContent=c;return c}
document.addEventListener('change',upd);
function dl(){const c=upd();if(c<N&&!confirm('Only '+c+' of '+N+' are complete. Download anyway?'))return;
let rows=['sample,q1_box,q2_zone,q3_move'];for(let n=1;n<=N;n++){const v=p=>document.getElementsByName(p+n)[0].value;
rows.push([n,v('q1_'),v('q2_'),v('q3_')].map(x=>'"'+x+'"').join(','));}
const b=new Blob([rows.join('\\n')],{type:'text/csv'});const u=URL.createObjectURL(b);const l=document.createElement('a');
l.href=u;l.download='spotcheck_answers.csv';l.click();}
</script></body></html>""".replace("__N__", str(len(cards))))
open(os.path.join(a.out_dir, "check.html"), "w").write("\n".join(html))
print(f"{len(cards)} samples ({len(rand_pick)} random, {len(far_pick)} long-distance matches; "
      f"{len(far)} such rows exist). Open {a.out_dir}/check.html")
