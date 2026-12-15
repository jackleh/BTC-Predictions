"""Does the retrospective toxicity-pull result peek? (2026-12-15) -- Yes.

diagnose.py and sweep_toxicity.py read the quote at the tick a fill is RECORDED,
which is after the fill. The live rule must act one tick (~30s) earlier. Same kF
maker fills, same frozen rule (drift < -0.02 OR momentum < -2bps):
  signal at the recording tick:  kept +$714  [+503, +927]
  signal one tick earlier:       kept -$389  [-622, -155]

Usage: .venv/bin/python -m analysis.fills.lookahead_check
"""
import sqlite3, numpy as np, bisect, collections
con=sqlite3.connect("file:data/btc_edge.db?mode=ro",uri=True)
rows=con.execute("""SELECT t.ticker,t.side,t.ts,t.pnl_cents,t.model_id FROM challenger_trades t JOIN challenger_predictions p
 ON p.id=t.prediction_id AND p.model_id=t.model_id WHERE t.status='settled' AND t.mode='paper' AND t.on_book=1
 AND t.model_id LIKE 'v2-mm%-kF' AND p.decided LIKE 'rest_%' ORDER BY t.ts""").fetchall()
can=dict(con.execute("select ts,close from candles where source='coinbase'")); Q={}
def quotes(t):
    if t not in Q: Q[t]=[(a,(b+c)/200 if b and c and b>0 and 0<c<100 else None) for a,b,c in con.execute("select ts,yes_bid,yes_ask from quotes where ticker=? order by ts",(t,))]
    return Q[t]
same=0; pnl=[]; sig={0:[],1:[]}; days=[]
for tk,side,ts,p,_ in rows:
    q=quotes(tk); tt=[x[0] for x in q]; i=bisect.bisect_right(tt,ts)-1; same+= i>=0 and tt[i]==ts
    sg=1 if side=="yes" else -1; pnl.append(p); days.append(ts//86400)
    for lag in (0,1):
        j=i-lag; d=m=None
        if j>=0:
            now,mid=q[j]
            c=[x for x in q if now-120<=x[0]<=now-45]
            if mid is not None and c:
                pr=min(c,key=lambda x:abs(x[0]-(now-60)))[1]
                if pr is not None: d=sg*(mid-pr)
            # last COMPLETED coinbase minute for lag 1; as the original computes it for lag 0
            b=now-now%60 - (60 if lag else 0)
            if b in can and b-60 in can: m=sg*(can[b]/can[b-60]-1)*1e4
        sig[lag].append((d is not None and d<-0.02) or (m is not None and m<-2.0))
pnl=np.array(pnl)/100; days=np.array(days)
print("fills",len(rows),"trade stamped exactly at a quote tick: %.1f%%"%(100*same/len(rows)),"baseline $%.0f"%pnl.sum())
for lag in (0,1):
    k=~np.array(sig[lag]); u,inv=np.unique(days[k],return_inverse=True); d=np.bincount(inv,weights=pnl[k])
    bt=np.random.default_rng(7).choice(d,(5000,len(d))).sum(1)
    print("signal %s: kept n=%d $%+.0f  95%% CI [%+.0f,%+.0f]"%(["at the tick the fill is recorded","one tick earlier (what live can see)"][lag],k.sum(),pnl[k].sum(),*np.quantile(bt,[.025,.975])))
