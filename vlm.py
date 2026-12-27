"""VLM check: LLaVA via Ollama (ollama pull llava; pip install ollama). Each image asked twice."""
import ollama, glob, time, csv
P=("This is a blister strip that should hold 10 identical tablets. Reply ACCEPT or REJECT, "
   "then one short reason. Reject for missing, broken, wrong-colour tablets, holes or smudges.")
with open("results_vlm.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["image","run","answer","seconds"])
    for p in sorted(glob.glob("strips/*.png"))[:10]:
        for run in (1,2):
            t=time.time()
            a=ollama.chat(model="llava",messages=[{"role":"user","content":P,"images":[p]}],options={"temperature":0})
            w.writerow([p,run,a["message"]["content"],round(time.time()-t,2)])
