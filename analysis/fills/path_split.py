"""Settled on-book P&L by execution path since the 2026-07-27 epoch, with day-block
bootstrap 95% CIs. Post-hoc and descriptive.

Usage: .venv/bin/python -m analysis.fills.path_split
"""
import sqlite3, numpy as np
con=sqlite3.connect("file:data/btc_edge.db?mode=ro",uri=True); E=1785189134
def rep(name,rows):
    for path in ("maker","taker"):
        r=[(d,p) for pa,d,p in rows if pa==path]
        if not r: continue
        d=np.array([x[0] for x in r]); p=np.array([x[1] for x in r])/100; _,i=np.unique(d,return_inverse=True); b=np.bincount(i,weights=p)
        t=np.random.default_rng(7).choice(b,(5000,len(b))).sum(1)
        print(f"{name:22s} {path} n={len(r):6d} ${p.sum():+9.2f} CI [{np.quantile(t,.025):+.0f},{np.quantile(t,.975):+.0f}] {100*p.mean():+.2f}c/trade")
q="""select case when p.decided like 'rest_%' then 'maker' else 'taker' end, t.ts/86400, t.pnl_cents from {t} t join {p} p on p.id=t.prediction_id {x} where t.status='settled' and t.on_book=1 and t.ts>=? {w}"""
rep("main model",con.execute(q.format(t="trades",p="predictions",x="",w=""),(E,)).fetchall())
rep("5 control books",con.execute(q.format(t="challenger_trades",p="challenger_predictions",x="and p.model_id=t.model_id",w="and t.model_id like 'v2-mm%-kF'"),(E,)).fetchall())
rep("15 toxicity books",con.execute(q.format(t="challenger_trades",p="challenger_predictions",x="and p.model_id=t.model_id",w="and t.model_id like 'v2tox%'"),(E,)).fetchall())
print("all active books total:",con.execute("select sum(pnl_cents)/100.0,count(*) from challenger_trades where status='settled' and on_book=1 and ts>=? and (model_id like 'v2tox%' or model_id like 'v2-mm%-kF')",(E,)).fetchone())
