"""Task 1: blister-strip inspection. Run: python inspect_rules.py
Makes 30 synthetic strip images, runs approach B (enhancement) and C (rules)."""
import cv2, numpy as np, csv, time, os
S = 1280/120                      # pixels per mm (120 mm field of view)
NOM = {"white":(232,232,232), "yellow":(80,215,235), "pink":(180,150,240)}  # BGR
CEN = [(int((24+18*c)*S), int((31+28*r)*S)) for r in range(2) for c in range(5)]
R = int(4*S)

def make(i, defect, batch, rng):
    img = np.full((960,1280,3), 45, np.uint8)
    dx, dy = rng.integers(-10,11,2)                  # about +/-1 mm position error
    cv2.rectangle(img,(int(15*S),int(15*S)),(int(105*S),int(75*S)),(150,150,150),-1)
    k = int(rng.integers(10))
    for j,(x,y) in enumerate(CEN):
        if defect=="missing" and j==k: continue
        col = NOM[batch]
        if defect=="wrong_colour" and j==k: col = NOM["pink" if batch!="pink" else "yellow"]
        cv2.circle(img,(x,y),R,col,-1,cv2.LINE_AA)
        if defect=="broken" and j==k: cv2.circle(img,(x+R,y),int(.7*R),(150,150,150),-1)
        if defect=="speck" and j==k: cv2.circle(img,(x+8,y-6),5,(40,40,40),-1)  # NOT programmed in C
    x,y = int((33+18*(k%4))*S), int(45*S)            # gap between tablet rows
    if defect=="smudge": cv2.ellipse(img,(x,y),(30,14),20,0,360,(60,60,60),-1)
    if defect=="pinhole": cv2.circle(img,(x,y),3,(255,255,255),-1,cv2.LINE_AA)
    img = cv2.warpAffine(img, np.float32([[1,0,dx],[0,1,dy]]), (1280,960), borderValue=(45,45,45))
    return np.clip(img + rng.normal(0,3,img.shape),0,255).astype(np.uint8)

def enhance(img):                                    # approach B
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return cv2.resize(g, None, fx=.75, fy=.75)

def inspect(img, batch):                             # approach C
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    n,_,st,_ = cv2.connectedComponentsWithStats((g>95).astype(np.uint8))
    b = 1+np.argmax(st[1:,4]); x0,y0 = st[b,0], st[b,1]     # locate the strip
    dx, dy = x0-int(15*S), y0-int(15*S)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
    ref = cv2.cvtColor(np.uint8([[NOM[batch]]]), cv2.COLOR_BGR2LAB)[0,0].astype(float)
    web = np.zeros(g.shape, np.uint8)
    cv2.rectangle(web,(x0+8,y0+8),(x0+st[b,2]-9,y0+st[b,3]-9),255,-1)
    reasons = []
    for j,(x,y) in enumerate(CEN):
        x,y = x+dx, y+dy
        m = np.zeros(g.shape, np.uint8); cv2.circle(m,(x,y),R-3,255,-1)
        cv2.circle(web,(x,y),R+6,0,-1)
        px = lab[m>0]; match = np.linalg.norm(px-ref,axis=1) < 18
        if match.mean() < .2:
            chroma = np.linalg.norm(np.median(px[:,1:],axis=0)-128)
            L = np.median(px[:,0])
            reasons.append(f"missing #{j+1}" if chroma<8 and L<185 else f"colour #{j+1}")
        elif match.mean() < .9: reasons.append(f"broken #{j+1}")
    foil = g[web>0]; med = np.median(foil)
    bad = ((np.abs(g.astype(float)-med) > 40) & (web>0)).astype(np.uint8)
    n,_,st,_ = cv2.connectedComponentsWithStats(bad)
    for a in st[1:,4]:
        if a >= 200: reasons.append("smudge")
        elif a >= 10: reasons.append("pinhole")
    return ("REJECT" if reasons else "ACCEPT"), "; ".join(reasons)

if __name__ == "__main__":
    rng = np.random.default_rng(1); os.makedirs("strips", exist_ok=True)
    kinds = ["good"]*12+["missing"]*4+["broken"]*4+["wrong_colour"]*3+["smudge"]*3+["pinhole"]*2+["speck"]*2
    rng.shuffle(kinds); rows=[]
    for i,d in enumerate(kinds):
        batch = ["white","yellow","pink"][i%3]; name=f"strip_{i+1:02d}.png"
        cv2.imwrite("strips/"+name, make(i,d,batch,rng))
        img = cv2.imread("strips/"+name)
        t=time.perf_counter(); enhance(img); tb=(time.perf_counter()-t)*1000
        t=time.perf_counter(); dec,why=inspect(img,batch); tc=(time.perf_counter()-t)*1000
        again = inspect(img,batch)[0]
        rows.append([name,batch,d,dec,why,again,round(tb,2),round(tc,2)])
    with open("results_C.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow("image batch truth decision reason repeat ms_B ms_C".split()); w.writerows(rows)
    for r in rows: print(*r)
