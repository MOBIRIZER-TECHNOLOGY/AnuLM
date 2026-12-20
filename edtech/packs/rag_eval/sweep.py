import json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; sys.path.insert(0,str(H))
import retrieval as R, hinglish as G
rb=R.rb
rows=[json.loads(x) for x in open(H/"questions.jsonl",encoding="utf-8")]; packs=R.load()
hin=[c["text"]+" "+c["topic"]+" "+c["chapter"] for ch,_,_ in packs for c in ch if c["lang"]=="hi"]+[q["question"]+" "+q["answer"] for _,_,qa in packs for q in qa if q["lang"]=="hi"]
eng=[c["text"] for ch,_,_ in packs for c in ch if c["lang"]=="en"]
h=G.Hinglish(hin,eng)
conv={r["q"]:(h.convert(r["q"]) if G.is_hinglish(r["q"]) else r["q"]) for r in rows}
for r in rows:
    if r["lang"]=="hl" or conv[r["q"]]!=r["q"]: print(r["part"][0],r["lang"],"|",r["q"],"->",conv[r["q"]])
vec=R.query_vectors([r["q"] for r in rows]+list(conv.values()))
class Conv(R.Now):
    def hits(self,q,v,k=3): return super().hits(conv[q],vec[conv[q]],k)
class Pool(R.Now):
    """one ranking over all books"""
    def __init__(s,packs,conv_on=True,w=1.0,mode="rrf"):
        s.c=[c for ch,_,_ in packs for c in ch]; s.v=np.concatenate([v for _,v,_ in packs]); s.b=rb.BM25(s.c); s.conv_on=conv_on; s.w=w; s.mode=mode
    def hits(s,q,v,k=5):
        q=conv[q] if s.conv_on else q; v=vec[q]; cos=s.v@v; kw=s.b.search(q,20,1); qw=rb.query_words(q); f={}
        if s.mode=="rrf":
            for lst,w in (([i for i,_ in kw],s.w),(list(np.argsort(-cos,kind="stable")[:20]),1.0)):
                for r,i in enumerate(lst): f[int(i)]=f.get(int(i),0)+w/(61+r)
        else:                                   # cosine plus a share of the word score
            top=max([x for _,x in kw] or [1]); d=dict(kw)
            for i in range(len(s.c)): f[i]=float(cos[i])+s.w*d.get(i,0)/top
        return [{"id":s.c[i]["id"],"score":x,"shared":sum(w in s.b.docs[i] for w in qw),"n":len(qw),"cos":float(cos[i])} for i,x in sorted(f.items(),key=lambda x:(-x[1],x[0]))[:k]]
if __name__=="__main__":
    def line(name,e):
        import io,contextlib
        with contextlib.redirect_stdout(io.StringIO()): m=R.measure(name,e,rows,vec)
        print(f"{name:34s}"+" | ".join(f"{p}: 1st {m[p,'all']['r1']}/{m[p,'all']['n']} mrr {m[p,'all']['mrr']/m[p,'all']['n']:.2f} given-right {m[p,'all']['first']} wrong {m[p,'all']['wrong']} none {m[p,'all']['none']} refused {m[p,'all']['refused']}/{m[p,'all']['m']} hl1st {m[p,'hl']['r1']}/{m[p,'hl']['n']}" for p in("dev","test","final")))
    line("today",R.Now(packs)); line("converted",Conv(packs)); line("pooled only",Pool(packs,False)); line("converted + pooled rrf",Pool(packs))
