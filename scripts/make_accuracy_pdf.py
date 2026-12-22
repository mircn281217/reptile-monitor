"""Make a one-file PDF of every accuracy test and its confidence range. Numbers are copied from
the scored files; 95% ranges use the Wilson method (same as score_spotcheck.py)."""
import csv, math, sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h) * 100, min(1, c + h) * 100

def rd(path):
    return list(csv.DictReader(open(path)))

out = sys.argv[1] if len(sys.argv) > 1 else "out/progress/28_accuracy_and_confidence.pdf"
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=20, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=4, keepWithNext=1)
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
S = ParagraphStyle("s", parent=B, fontSize=8.5, leading=11, textColor=colors.HexColor("#444444"))
C = ParagraphStyle("c", parent=B, fontSize=8.5, leading=11)

def tbl(rows, widths, hl=None):
    data = [[Paragraph(str(x), C) for x in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8ecf1")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    t.setStyle(TableStyle(st)); return t

def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n}", f"{100*k/n:.0f}%", f"{lo:.0f}-{hi:.0f}%"

story = []
story += [Paragraph("Reptile Monitor: accuracy tests and confidence", H1),
          Paragraph("Zoë Yu · V1 Michigan project studio · generated 2026-12-03", S), Spacer(1, 8)]
story += [Paragraph("How to read this", H2),
 Paragraph("<b>Agreement</b> is the share of labels where the tool and my hand-coded answer match. <b>Kappa</b> is agreement beyond chance (1 is perfect, 0 is chance, below 0 is worse than chance). "
           "<b>95% range</b> is the Wilson interval: if I repeated the test on new frames, the true agreement would fall inside this range about 95 times in 100. A wide range means the sample is small. "
           "Scoring is strict: a frame where the tool says 'not visible' counts as a miss. Seconds next to each other are not independent, so real ranges are wider than printed for the two clip tests.", B)]

story += [Paragraph("1. All tests at a glance", H2)]
n360 = 360
rows = [["Test", "What was scored", "Result", "95% range", "Kappa", "Confidence in it"]]
def clip(name, what, k, kap, conf):
    kk, p, r = pct(k, n360)
    rows.append([name, what, f"{p} ({k}/{n360}, approx.)", r + " (approx.)", kap, conf])
clip("Clip 1 (tuned run)", "Zone, 3 animals x 120 s", 335, "0.87", "Medium. Human re-clicks were used and I tuned on it.")
clip("Clip 1 (tuned run)", "Walking vs still", 263, "0.50", "Low to medium. Two animals' labels were default-filled, so generous.")
clip("Clip 2 (untouched)", "Zone", 252, "0.53", "Medium. Best honest number, but found a bug, so no longer held-out.")
clip("Clip 2 (untouched)", "Walking vs still", 212, "0.30", "Low. Leaf made animal 3 look like walking; animal 2 was lost.")
rows.append(["Long video spot-check 1 (before swap fix)", "Box on walker, 29 random frames", *[pct(27, 29)[1] + " (27/29)", pct(27, 29)[2], "-", "Medium. 40 frames, one video, scored by me."]])
rows.append(["Long video spot-check 2 (after fix, seed 11)", "Box on walker, 23 random frames", pct(21, 23)[1] + " (21/23)", pct(21, 23)[2], "-", "Medium. Same limits."])
rows.append(["Long video spot-check 2", "Zone, tool-measured frames only", pct(12, 14)[1] + " (12/14)", pct(12, 14)[2], "0.78", "Low to medium. Only 14 frames."])
rows.append(["Long video spot-check 2", "Walking vs still, tool-measured frames only", pct(14, 14)[1] + " (14/14)", pct(14, 14)[2], "1.00", "Low. Only 14 frames; kappa needs both labels present."])
rows.append(["Long video spot-check 2", "Matched-far frames: box on walker", pct(10, 10)[1] + " (10/10)", pct(10, 10)[2], "-", "Low. Only 10 frames."])
story += [tbl(rows, [1.1*inch, 1.3*inch, 1.0*inch, 0.8*inch, 0.55*inch, 1.85*inch])]
story += [Paragraph("Clip 1 and 2 ranges are approximate: I used 360 labels (3 animals x 120 s) because the exact count of non-default labels was not saved. Treat them as rough. "
                    "Percentages are from the saved score tables (clip 1 zone 93%, state 73%; clip 2 zone 70%, state 59%).", S)]

story += [PageBreak(), Paragraph("2. Clip 2 by animal (the honest test)", H2),
  tbl([["Animal", "Zone", "State", "What happened"],
       ["1 (centre, easy)", "100%", "100%", "Sitting still the whole clip."],
       ["2 (bottom left)", "21%", "25%", "Lost at about frame 31 when its mask overlapped animal 3. Tracked in only 30 of 120 frames."],
       ["3 (behind a leaf)", "88%", "52%", "The leaf moved the mask centre, so the tool called it walking for 55 frames when the key says stationary."]],
      [1.2*inch, 0.6*inch, 0.6*inch, 4.5*inch]),
  Paragraph("Caution: the key was mostly default labels (animals 1 and 2 are one label each), so these numbers are rough and can inflate agreement.", S)]

story += [Paragraph("3. Long-video blind spot-checks (49 minutes, 3 tortoises)", H2),
  Paragraph("I judged 40 random and far-match frames by eye without seeing the tool's answers, then scored them. Spot-check 1 was run before the ID-swap fix, spot-check 2 after (a measured jump over 400 px onto another animal's last box is now dropped).", B)]
def scorerows(path):
    r = [["Question", "Agree", "n", "Percent", "95% range", "Kappa"]]
    for d in rd(path):
        lo = max(0.0, float(d["range_low"])); hi = float(d["range_high"])
        r.append([d["what"], d["agree"], d["n"], d["percent"] + "%", f"{lo:.0f}-{hi:.0f}%", d["kappa"] or "-"])
    return r
story += [Paragraph("<b>Spot-check 1 (before fix)</b>", B), tbl(scorerows("out/spotcheck/spotcheck_scores.csv"), [2.4*inch, 0.5*inch, 0.4*inch, 0.7*inch, 0.8*inch, 0.6*inch]), Spacer(1, 6),
          Paragraph("<b>Spot-check 2 (after fix, seed 11)</b>", B), tbl(scorerows("out/spotcheck2/spotcheck_scores.csv"), [2.4*inch, 0.5*inch, 0.4*inch, 0.7*inch, 0.8*inch, 0.6*inch]),
  Paragraph("Far-match zone and movement score 0% on purpose: matched-far rows are never given a zone or a state, so they are not counted. "
            "The tool had no position on about half of the random frames, so it undercounts walking. "
            "The wrong boxes were in segment 22 (about 2,561-2,588 s, walker near animal 2); they were marked inferred and are not in the measured numbers. Segment 22 is still uncertain.", S)]

story += [Paragraph("4. Other checks", H2),
  tbl([["Check", "Result", "Confidence"],
       ["ID 2 (hidden behind palm leaves)", "Checked by eye, one crop per minute for 49 minutes. Same tortoise sits still from about 07:00 to the end: 2,100 s human-confirmed still.", "Human-confirmed, not measured. Kept apart from measured time."],
       ["Camera drift check (fixed camera)", "Compares frames; flags a shift over 3 px.", "Pass on the tortoise clips. Failed on handheld snake clips (82 px worst)."],
       ["Snake clips (3 x 30 s)", "Tracked in every frame, but handheld shake gave false 'walking' (21 of 29 s) until corrected.", "Not validated. No hand-coded snake key yet."],
       ["Twelve Labs (optional video AI)", "No 'moving in place' concept; saw 2 of 3 tortoises.", "Low. Suggestions only; never used in measured numbers."],
       ["Automated tests", "pytest: 59 passed.", "Checks the code runs as designed, not that the animals are right."]],
      [1.6*inch, 3.3*inch, 2.0*inch])]

story += [Paragraph("5. What I can and cannot claim", H2),
  Paragraph("&bull; Walking vs still and zone use look right on the frames where the tool measured (14 frames checked), but that sample is small.<br/>"
            "&bull; The tool finds the walker on about 9 in 10 random frames (range 73-98%).<br/>"
            "&bull; It undercounts walking because about half of the random frames had no measured position.<br/>"
            "&bull; Animal 2 is not measured; its still time is human-confirmed.<br/>"
            "&bull; Distances are in pixels, are lower bounds at 1 frame per second, and are not in cm.<br/>"
            "&bull; Mating, biting and fighting are not detected. The alerts (long rest, out of view, close contact) are simple rules, not validated behavior calls.<br/>"
            "&bull; Everything was checked by one person (me) on one camera and one enclosure. A third, fresh clip is the next real test.", B)]
SimpleDocTemplate(out, pagesize=letter, leftMargin=0.7*inch, rightMargin=0.7*inch, topMargin=0.7*inch, bottomMargin=0.7*inch,
                  title="Reptile Monitor: accuracy tests and confidence", author="Zoë Yu").build(story)
print("wrote", out)
