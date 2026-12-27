import csv, statistics as st, cv2, numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import *
from xml.sax.saxutils import escape
R=list(csv.DictReader(open("results_C.csv")))
bad=[r for r in R if r["truth"]!="good"]; miss=[r for r in bad if r["decision"]=="ACCEPT"]
fr=sum(r["truth"]=="good" and r["decision"]=="REJECT" for r in R)
tc=st.mean(float(r["ms_C"]) for r in R); tm=max(float(r["ms_C"]) for r in R); tb=st.mean(float(r["ms_B"]) for r in R)
rep=sum(r["decision"]==r["repeat"] for r in R)
cv2.imwrite("fig.png", np.hstack([cv2.resize(cv2.imread("strips/strip_%02d.png"%i),(426,320)) for i in (7,2,6)]))
S=getSampleStyleSheet(); story=[]
def H(t): story.append(Paragraph(t,S["Heading2"]))
def P(t): story.append(Paragraph(t,S["BodyText"]))
def T(d,w):
    d=[[Paragraph(str(c),S["BodyText"]) for c in r] for r in d]
    story.append(Table(d,colWidths=w,repeatRows=1,style=[("GRID",(0,0),(-1,-1),.4,colors.grey),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dde6f0")),("VALIGN",(0,0),(-1,-1),"TOP")])); story.append(Spacer(1,8))
story.append(Paragraph("Assignment 1, Task 1: Comparing Inspection Approaches",S["Title"]))
P("Name: ______________________ &nbsp; Register no: ______________ &nbsp; Course: ______________")
H("1. Method and assumptions")
P("30 strip images (1280x960, 120x90 mm, about 10.7 px/mm) were <b>synthetically generated</b> in Python, not photographed: 12 good and 18 defective. Added noise and about 1 mm position shift. They have no real glare, motion blur or flicker, so results are optimistic. Batch colour is known. A foil pin-hole is assumed to show as a bright dot. A dark speck on a tablet was deliberately left out of the rules, to test an unseen defect.")
story.append(Image("fig.png",width=510,height=128)); P("<i>Samples: missing tablet, broken tablet, speck.</i>")
H("2. The three approaches")
P("<b>A, manual:</b> an inspector views the raw image and keys accept or reject. <b>B, aided:</b> the same, after grayscale histogram equalisation and resizing. Equalisation here removes colour, so B is unsuitable for colour checks. <b>C, automated:</b> locate the strip, compare each tablet's Lab colour and matching area with the batch value, then search the foil for bright or dark blobs.")
H("3. Agreement and timing")
T([["Measure","A manual","B aided","C automated"],
["Intra-rater kappa","Pending human trial","Pending human trial",f"1.00 ({rep}/30 identical on re-run)"],
["Inter-rater kappa","Pending human trial","Pending human trial","Not applicable (one deterministic program)"],
["Processing time","Pending",f"{tb:.1f} ms enhancement only; human time pending",f"mean {tc:.0f} ms, max {tm:.0f} ms"],
["Defects missed","Pending","Pending",f"{len(miss)}/{len(bad)} ({100*len(miss)/len(bad):.1f}%)"],
["False rejects","Pending","Pending",f"{fr}/{len(R)-len(bad)}"]],[110,95,120,185])
P(f"Cohen's kappa = (p<sub>o</sub> - p<sub>e</sub>) / (1 - p<sub>e</sub>), where p<sub>o</sub> is observed and p<sub>e</sub> chance agreement. A and B need three real evaluators over two rounds (manual.py, then kappa.py). C is repeatable, but that does not make it correct. At 4 strips/s the budget is 250 ms per strip, so C fits on the test machine (excluding camera capture, image saving and gate signal); confirm on the edge PC.")
H("4. Feature comparison")
T([["Feature","A","B","C"],
["Speed (strips/s)","Expected well below 4","Expected well below 4",f"about {1000/tc:.0f} (processing only)"],
["Repeatability","Varies with fatigue","Varies","Same input, same output"],
["Objectivity","Low","Low to medium","High (fixed thresholds)"],
["Non-contact","Yes","Yes","Yes"],
["Precision","By eye, not measured","Zoom helps viewing","0.094 mm per pixel; accuracy needs calibration"],
["Continuous operation","No, needs breaks","No","Yes, with maintenance"],
["Traceability","Handwritten or keyed","Keyed","Image and reason logged"],
["New defect types","Good","Good","Poor until reprogrammed"],
["Cost (assumed)","Recurring wages","Camera plus wages","Higher initial, within Rs 2,00,000 target"]],[120,120,110,160])
H("5. Related fields")
T([["Field","Input to output","Role here"],["Image processing","Image to image","Equalise, resize, filter"],["Computer vision","Image to information","Decide presence, colour, defects"],["Machine vision","Scene to industrial action","Camera, light, computer and reject gate"],["Computer graphics","Model to image","Drawing the synthetic test strips"]],[120,150,240])
H("6. Limits and corrective measures")
P("<b>Manual capacity:</b> 4 strips/s for 8 hours is 115,200 strips, or 1,152,000 tablets, with 0.25 s per strip. One person cannot be expected to sustain this. Splitting work among inspectors, rotation and breaks help, but do not remove variability.")
P(f"<b>Unseen defect:</b> C accepted {len(miss)} strips: "+", ".join(r["image"]+" ("+r["truth"]+")" for r in miss)+". A rule system checks only what it was told to check. Add a golden-template difference or anomaly detector, send doubtful strips to a person, audit samples, and add rules for new defects.")
H("7. Vision-language model validation")
P("Planned: LLaVA through Ollama on strips 01-10, fixed prompt, temperature 0, two runs each (vlm.py). <b>Not yet run; no results are claimed.</b>")
T([["Criterion","A / B","C (measured or by design)","VLM"],["Repeatability","Pending","Identical on re-run","Pending"],["Explainability","Inspector's reason","Named rule and tablet number","Pending"],["Latency","Pending",f"{tc:.0f} ms","Pending"],["Detection reliability","Pending",f"{len(bad)-len(miss)}/{len(bad)} synthetic defects","Pending"]],[125,100,165,120])
H("8. Choice and its limits")
P(f"<b>Choose C</b>, because it meets the processing-time budget, is repeatable and logs a reason for every rejection. It is <b>not yet acceptable for release</b>: its {100*len(miss)/len(bad):.1f}% miss rate on this test is above the 0.5% limit. To support 0.5% with about 95% confidence needs roughly 600 representative defective strips with zero misses. Real images, controlled diffuse or polarised lighting, short exposure and an unseen-defect check are needed first. This choice rests on C's measurements and the nature of manual work; the measured comparison with A and B is still pending.")
story.append(PageBreak()); H("Appendix A: all automated decisions")
T([["Image","Batch","Truth","Decision","Reason","ms"]]+[[r["image"][:-4],r["batch"],r["truth"],r["decision"],r["reason"] or "-",r["ms_C"]] for r in R],[60,45,80,60,200,55])
story.append(PageBreak()); H("Appendix B: code")
small=S["Code"].clone("s",fontSize=6.5,leading=8,leftIndent=0)
for f in ["inspect_rules.py","manual.py","kappa.py","vlm.py"]:
    P("<b>"+f+"</b>"); story.append(Preformatted(open(f).read(),small,maxLineLength=125,newLineChars=""))
SimpleDocTemplate("/mnt/user-data/outputs/Task1_Inspection_Report.pdf",pagesize=A4,leftMargin=40,rightMargin=40).build(story)
