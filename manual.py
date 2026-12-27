"""Approaches A and B. Run: python manual.py NAME ROUND A|B   (keys: a=accept, r=reject)"""
import cv2, csv, sys, glob, time, random, os
from inspect_rules import enhance
name, rnd, mode = sys.argv[1:4]
files = sorted(glob.glob("strips/*.png")); random.shuffle(files)
new = not os.path.exists("grades.csv")
with open("grades.csv","a",newline="") as f:
    w=csv.writer(f)
    if new: w.writerow(["rater","round","mode","image","decision","seconds"])
    for p in files:
        img=cv2.imread(p); batch=["white","yellow","pink"][(int(p[-6:-4])-1)%3]
        show = enhance(img) if mode=="B" else img
        t=time.time(); cv2.imshow("strip",show); cv2.setWindowTitle("strip",f"batch colour: {batch}")
        k=0
        while k not in (ord("a"),ord("r")): k=cv2.waitKey(0)&255
        w.writerow([name,rnd,mode,os.path.basename(p),"ACCEPT" if k==ord("a") else "REJECT",round(time.time()-t,2)])
