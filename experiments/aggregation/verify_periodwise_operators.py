"""Verify periodwise operator results."""
import argparse, csv, hashlib, math
from pathlib import Path
from statistics import mean
P=Path(__file__).resolve().parent
SRC=P/'source'
PRIMARY_NEW=["FFDWA-theta1","FFDWG-theta1","FFAAWA-theta2","FFAAWG-theta2","GFFHM-p1-q1"]
SENS=["FFDWA-theta2","FFDWG-theta2","FFAAWA-theta3","FFAAWG-theta3","GFFHM-p05-q05"]
METRICS=['objective_F','common_pair_L','expert_score_state_MAE','expert_accuracy_state_MAE',
'expert_score_trend_MAE','expert_accuracy_trend_MAE','worst_group_score_trend_MAE',
'worst_group_accuracy_trend_MAE','weighted_group_score_trend_MAE','weighted_group_accuracy_trend_MAE',
'singleton_score_trend_MAE','singleton_accuracy_trend_MAE','Hamming','cubic_cosine']
RHO='trend_S_Pearson_72_meanexpert'
def read(p): 
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def check_manifest():
    for r in read(P/'source_manifest.csv'):
        b=(SRC/r['file']).read_bytes()
        assert hashlib.sha256(b).hexdigest()==r['sha256'],r['file']
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['git_blob_sha1'],r['file']
def ids(r):return int(r['alternative']),int(r['criterion'])
def sh(x):u,v=[i**3 for i in x];return ((1+u-v)/2,u+v)
def p3(x):u,v=[i**3 for i in x];return (u,v,1-u-v)
def diff(x):return [x[i+1]-x[i] for i in range(len(x)-1)]
def rmsdist(s,h):return s*s+.75*h*h
def pearson(x,y):
    a=[v-mean(x) for v in x];b=[v-mean(y) for v in y]
    return sum(i*j for i,j in zip(a,b))/math.sqrt(sum(i*i for i in a)*sum(i*i for i in b))
def pm2(x):return 0 if 0 in x else math.sqrt(3/sum(1/(v*v) for v in x))
def gm(x):return math.prod(x)**(1/3)
def op(e,kind):
    if kind.startswith('FFD'):
        theta=float(kind[-1])
        def m(x):return 0 if 0 in x else 1/(1+mean(((1-v)/v)**theta for v in x)**(1/theta))
    elif kind.startswith('FFAA'):
        theta=float(kind[-1])
        def m(x):return 0 if 0 in x else math.exp(-mean((-math.log(v))**theta for v in x)**(1/theta))
    elif kind.startswith('FFSS'):m=pm2
    else:m=gm
    out=[]
    for t in range(3):
        u,v=zip(*(p3(e[k][t])[:2] for k in range(3)))
        if kind.startswith('GFFHM'):
            p=.5 if kind.endswith('p05-q05') else 1
            pairs=[(i,j) for i in range(3) for j in range(i,3)]
            # Direct scalar formula: 6 unordered terms incl. diagonal, p=q.
            a=math.prod(1-u[i]**p*u[j]**p for i,j in pairs)**(1/6)
            b=math.prod(1-(1-v[i])**p*(1-v[j])**p for i,j in pairs)**(1/6)
            U,V=(1-a)**(1/(2*p)),1-(1-b)**(1/(2*p))
        elif 'WA-' in kind:U,V=1-m([1-x for x in u]),m(v)
        else:U,V=m(u),1-m([1-x for x in v])
        assert min(U,V)>=0 and U+V<=1+1e-12
        out.append((U**(1/3),V**(1/3)))
    return out
def evaluate(e,z,lab):
    es,eh=zip(*[list(zip(*(sh(p) for p in a))) for a in e])
    zs,zh=zip(*(sh(p) for p in z)); ds,dh=diff(zs),diff(zh)
    ss,hh=[diff(s) for s in es],[diff(h) for h in eh]
    F=mean(math.sqrt(mean(rmsdist(s-a,h-b) for s,h,a,b in zip(zs,zh,es[k],eh[k]))) for k in range(3))
    sm=mean(abs(zs[t]-es[k][t]) for k in range(3) for t in range(3))
    hm=mean(abs(zh[t]-eh[k][t]) for k in range(3) for t in range(3))
    st=mean(abs(ds[t]-ss[k][t]) for k in range(3) for t in range(2))
    ht=mean(abs(dh[t]-hh[k][t]) for k in range(3) for t in range(2))
    losses=[];gs=[];gh=[];weights=[];grouprows=[]
    for g in range(2):
        ix=[k for k in range(3) if int(lab[k])==g];w=len(ix)/3
        a=[ds[t]-mean(ss[k][t] for k in ix) for t in range(2)]
        b=[dh[t]-mean(hh[k][t] for k in ix) for t in range(2)]
        l=w*mean(rmsdist(x,y) for x,y in zip(a,b))
        s=mean(map(abs,a));h=mean(map(abs,b))
        losses.append(l);gs.append(s);gh.append(h);weights.append(w)
        grouprows.append((len(ix),l,s,h))
    ham=[];cos=[]
    for k in range(3):
        for t in range(3):
            a,b=p3(e[k][t]),p3(z[t]);ham.append(sum(abs(i-j) for i,j in zip(a,b))/2)
            cos.append(sum(i*j for i,j in zip(a,b))/math.sqrt(sum(i*i for i in a)*sum(j*j for j in b)))
    i=weights.index(1/3)
    return dict(zip(METRICS,(F,max(losses),sm,hm,st,ht,max(gs),max(gh),sum(w*s for w,s in zip(weights,gs)),sum(w*h for w,h in zip(weights,gh)),gs[i],gh[i],mean(ham),mean(cos)))),ds,[mean(ss[k][t] for k in range(3)) for t in range(2)],grouprows
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--matlab',action='store_true');args=ap.parse_args()
    check_manifest()
    raw=read(SRC/'raw_normalized_324.csv');nr=read(SRC/'trajectory_nodes_648.csv')
    diag=read(SRC/'optimizer_diagnostics_72.csv');old=read(SRC/'cell_metrics_216.csv')
    oldsum=read(SRC/'trajectory_method_summary.csv');oldsim=read(SRC/'trajectory_similarity_summary.csv')
    methods=[r['method'] for r in oldsum]+['FFSSWA-periodwise','FFSSWG-periodwise']+PRIMARY_NEW+SENS
    rawmap={(*ids(r),int(r['expert']),int(r['period'])):(float(r['normalized_mu']),float(r['normalized_nu'])) for r in raw}
    nodemap={(*ids(r),r['method'],int(r['period'])):(float(r['mu']),float(r['nu'])) for r in nr}
    labels={ids(r):r['labels'] for r in diag if r['mode']=='Pair'}
    oldmap={(*ids(r),r['method']):r for r in old}
    assert len(rawmap)==324 and len(nodemap)==648 and len(labels)==36 and len(oldmap)==216
    results={}; allnodes={}; allgroups={}; px={m:[] for m in methods};py={m:[] for m in methods}
    olderr=0; op_err=0; aa_limit=0
    for m in PRIMARY_NEW+SENS:
        for q in [(0,0),(1,0),(0,1),(.4,.7),(.6,.4)]:
            r=op([[q]*3]*3,m)
            assert max(abs(x-y) for z in r for x,y in zip(z,q))<1e-8
        e=[[(.4,.5)]*3,[(.7,.3)]*3,[(.6,.6)]*3]
        r=op(e,m); z=op([e[2],e[0],e[1]],m)
        assert max(abs(x-y) for p,q in zip(r,z) for x,y in zip(p,q))<1e-12
    for a in range(1,5):
        for c in range(1,10):
            e=[[rawmap[a,c,k,t] for t in range(1,4)] for k in range(1,4)]
            for m in methods:
                if m not in methods[:6]:z=op(e,m)
                else:
                    z=[nodemap[a,c,m,t] for t in range(1,4)]
                    if m in ['FFWA-periodwise','FFWG-periodwise']:
                        op_err=max(op_err,max(abs(x-y) for p,q in zip(z,op(e,m)) for x,y in zip(p,q)))
                        aa='FFAAWA-theta1' if m=='FFWA-periodwise' else 'FFAAWG-theta1'
                        aa_limit=max(aa_limit,max(abs(x-y) for p,q in zip(z,op(e,aa)) for x,y in zip(p,q)))
                assert all(min(p)>=0 and sum(x**3 for x in p)<=1+1e-10 for p in z)
                row,x,y,g=evaluate(e,z,labels[a,c]);results[a,c,m]=row
                px[m]+=x;py[m]+=y
                for t,p in enumerate(z,1):allnodes[a,c,m,t]=p
                for k,v in enumerate(g):allgroups[a,c,m,k]=v
                if m in methods[:6]:
                    olderr=max(olderr,max(abs(row[k]-float(oldmap[a,c,m][k])) for k in METRICS[:12]))
    summary={m:{**{k:mean(row[k] for (a,c,n),row in results.items() if n==m) for k in METRICS},RHO:pearson(px[m],py[m])} for m in methods}
    for r,s in zip(oldsum,oldsim):
        assert r['method']==s['method'];m=r['method']
        olderr=max(olderr,max(abs(summary[m][k]-float(r[k])) for k in METRICS[:12]),max(abs(summary[m][k]-float(s[k])) for k in ['Hamming','cubic_cosine',RHO]))
    assert olderr<1e-10 and op_err<1e-10 and aa_limit<1e-10,(olderr,op_err,aa_limit)
    print('ARCHIVED_BASELINE_REPRODUCTION_PASS',f'cell/summary maxerr={olderr:.3g}',f'operator limit maxerr={op_err:.3g}',f'AA limit maxerr={aa_limit:.3g}')
    keys=['objective_F','common_pair_L','Hamming','cubic_cosine','expert_score_state_MAE','expert_accuracy_state_MAE','worst_group_score_trend_MAE','worst_group_accuracy_trend_MAE',RHO]
    print('INDEPENDENT OPERATOR CHECK')
    print('method,'+','.join(keys))
    for m in ['Pair','FFWA-periodwise','FFWG-periodwise','FFSSWA-periodwise','FFSSWG-periodwise']+PRIMARY_NEW+SENS:
        print(m+','+','.join(f'{summary[m][k]:.9f}' for k in keys))
    if args.matlab:
        out=P/'outputs_MATLAB'
        rr=read(out/'all_cell_metrics.csv');nn=read(out/'all_trajectory_nodes.csv');gg=read(out/'all_group_metrics.csv');sr=read(out/'all_method_summary.csv')
        assert len(rr)==len(results)==648 and len(nn)==len(allnodes)==1944 and len(gg)==len(allgroups)==1296 and len(sr)==18
        assert len({(*ids(r),r['method']) for r in rr})==648
        assert len({(*ids(r),r['method'],int(r['period'])) for r in nn})==1944
        assert len({(*ids(r),r['method'],int(r['group_label'])) for r in gg})==1296
        assert set(r['method'] for r in sr)==set(methods)
        err=0
        for r in rr:
            val=results[(*ids(r),r['method'])]
            err=max(err,max(abs(float(r[k])-val[k]) for k in METRICS))
        for r in nn:
            p=allnodes[(*ids(r),r['method'],int(r['period']))]
            err=max(err,abs(float(r['mu'])-p[0]),abs(float(r['nu'])-p[1]))
        for r in gg:
            v=allgroups[(*ids(r),r['method'],int(r['group_label']))]
            err=max(err,max(abs(float(r[k])-x) for k,x in zip(['group_size','common_pair_L_g','score_trend_MAE','accuracy_trend_MAE'],v)))
        for r in sr:
            err=max(err,max(abs(float(r[k])-summary[r['method']][k]) for k in METRICS+[RHO]))
        assert err<1e-10,err
        print('PERIODWISE_OPERATORS_INDEPENDENT_AUDIT_PASS',f'maxerr={err:.3g}; 648 cells, 1944 nodes, 1296 groups, 18 summaries')
        (out/'independent_audit.txt').write_text(f'PERIODWISE_OPERATORS_INDEPENDENT_AUDIT_PASS\nmaxerr={err:.16g}\n648 cells; 1944 nodes; 1296 groups; 18 summaries\n')
if __name__=='__main__':main()
