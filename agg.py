import json, glob, os, sys, csv, math
from collections import defaultdict
R = sys.argv[1]
ORG = ["Bladder","Bone","Obturator Internus","Peripheral Zone","Transition Zone","Rectum","Seminal Vesicle","Neurovascular Bundle"]
AB = ["Bla","Bone","OI","PZ","TZ","Rec","SV","NVB"]
SETS = ["synthetic","AS_baseline_prealign","AS_consecutive_prealign"]
RUNS = ["text_lam08","multihot_lam08","text_lamcond","text_synthonly","text_intersubj"]
def npairs(d):
    p=os.path.join(d,"per_pair.csv")
    if not os.path.exists(p): return 0
    with open(p) as f: return len({r["pair_id"] for r in csv.DictReader(f)})
def load(run, s, lam=None):
    out=[]
    for sd in sorted(glob.glob(f"{R}/{run}/seed*")):
        d=f"{sd}/reg_eval_{s}" + (f"_lam{lam}" if lam is not None else "")
        if os.path.exists(d+"/summary.json"): out.append((json.load(open(d+"/summary.json")), npairs(d)))
    return out
def ms(v):
    v=[x for x in v if x is not None and not (isinstance(x,float) and math.isnan(x))]
    if not v: return "–"
    m=sum(v)/len(v)
    if len(v)==1: return m
    sd=(sum((x-m)**2 for x in v)/(len(v)-1))**.5
    return (m,sd)
def f(x,p=3,scale=1):
    if x=="–": return x
    if isinstance(x,tuple): return f"{x[0]*scale:.{p}f}±{x[1]*scale:.{p}f}"
    return f"{x*scale:.{p}f}"
for s in SETS:
    print(f"\n## {s}\n")
    lamfor = "0.75" if s=="synthetic" else "0.8"
    rows=[]
    for run in RUNS:
        lam = lamfor if run=="text_lamcond" else None
        L=load(run,s,lam)
        if not L: continue
        for mode in ["all","composed","heldout","null"]:
            if mode=="heldout" and run!="text_lam08": continue
            rows.append((f"{run}{' (λ='+lam+')' if lam else ''}",mode,L))
    base=load("text_lam08",s)
    rows.insert(0,("identity (no reg)","identity",base[:1]))
    print(f"n_pairs={base[0][1] if base else '?'}\n")
    print("| run | mode | seeds | Dice | HD95 mm | fold % | std logJ | EPE mm | " + " | ".join(AB)+" |")
    print("|"+"---|"*(8+len(AB)))
    for name,mode,L in rows:
        g=[x[0][mode] for x in L if mode in x[0]]
        if not g: continue
        L=[x for x in L if mode in x[0]]
        cells=[f(ms([x["dice"] for x in g])),f(ms([x["hd95_mm"] for x in g]),2),f(ms([x["fold_pct"] for x in g]),2),f(ms([x["std_logjac"] for x in g]),2),f(ms([x["epe_mm"] for x in g]),2)]
        cells+= [f(ms([x["per_organ_dice"][o] for x in g])) for o in ORG]
        print(f"| {name} | {mode} | {len(L)} | "+" | ".join(cells)+" |")
    # selectivity
    print("\nSelectivity (single-organ prompt vs 'all'), Dice points ×100:\n")
    print("| run | mean target gain | mean non-target change | "+" | ".join("gain "+a for a in AB)+" |")
    print("|"+"---|"*(3+len(AB)))
    for run in RUNS:
        lam = lamfor if run=="text_lamcond" else None
        L=load(run,s,lam)
        if not L: continue
        sel=[x[0]["selectivity"] for x in L]
        cells=[f(ms([x["mean_target_gain"] for x in sel]),2,100),f(ms([x["mean_nontarget_change"] for x in sel]),2,100)]
        cells+=[f(ms([x["target_gain_vs_all"][o] for x in sel]),2,100) for o in ORG]
        print(f"| {run} | "+" | ".join(cells)+" |")
# lambda sweep
print("\n## text_lamcond λ sweep (mean over seeds; composed Dice / all Dice / fold% (all) / target gain×100)\n")
for s in SETS:
    lams=sorted({p.split("_lam")[-1] for p in glob.glob(f"{R}/text_lamcond/seed*/reg_eval_{s}_lam*")},key=float)
    print(f"\n{s}:\n\n| λ | seeds | Dice all | Dice composed | HD95 composed | fold % (all) | target gain | "+" | ".join(AB)+" (composed) |")
    print("|"+"---|"*(7+len(AB)))
    for lam in lams:
        L=load("text_lamcond",s,lam); d=[x[0] for x in L]
        cells=[f(ms([x["all"]["dice"] for x in d])),f(ms([x["composed"]["dice"] for x in d])),f(ms([x["composed"]["hd95_mm"] for x in d]),2),f(ms([x["all"]["fold_pct"] for x in d]),2),f(ms([x["selectivity"]["mean_target_gain"] for x in d]),2,100)]
        cells+=[f(ms([x["composed"]["per_organ_dice"][o] for x in d])) for o in ORG]
        print(f"| {lam} | {len(L)} | "+" | ".join(cells)+" |")
