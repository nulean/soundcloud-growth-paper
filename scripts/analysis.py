import pandas as pd, numpy as np, json, warnings
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=os.path.join(ROOT,'data'); F=os.path.join(ROOT,'paper','figures')+'/'; RES=os.path.join(ROOT,'results')
rng=np.random.default_rng(7)
BLUE,ORANGE,GRAY,INK,INK2,GRID='#257de0','#f47230','#b9b9b9','#191919','#666666','#e7e7e7'
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':9,'axes.edgecolor':'#c2c2c2',
 'axes.labelcolor':INK2,'xtick.color':INK2,'ytick.color':INK2,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.6,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200,'savefig.bbox':'tight','legend.frameon':False})
t=pd.read_csv(R+'/clean_tracks.csv')
for c in ['f_collab','f_prod','f_hashtag','f_emoji','f_caps','has_genre']: t[c]=t[c].astype(str).eq('True').astype(int)
t['dormant']=((t.plays<100)&(t.age_days>30)).astype(int)
out={'dormant':t[t.dormant==1].groupby('artist').size().to_dict(),'n_all':len(t)}
t_all=t.copy(); t=t[t.dormant==0].copy()
host=t[t.artist!='suban'].copy(); sub=t[t.artist=='suban'].copy()
# ---------- 1. age elasticity (fixed effects) ----------
m_fe=smf.ols('log_plays ~ log_age + C(artist)',data=host).fit(cov_type='cluster',cov_kwds={'groups':host.artist})
beta=m_fe.params['log_age']; out['beta']=beta; out['beta_se']=m_fe.bse['log_age']; out['beta_r2']=m_fe.rsquared
m_fe2=smf.ols('log_plays ~ log_age + I(log_age**2) + C(artist)',data=host).fit()
out['beta_quad']=[m_fe2.params['log_age'],m_fe2.params['I(log_age ** 2)'],m_fe2.pvalues['I(log_age ** 2)']]
# imputation of interval-censored ages: draw log-uniform within [lo,hi]
def draw_age(d):
    lo=np.log10(d.age_lo.clip(lower=0.25)); hi=np.log10(d.age_hi.clip(lower=0.5))
    return rng.uniform(lo,hi)
bs=[]
for i in range(300):
    h=host.copy(); h['log_age']=draw_age(h)
    bs.append(smf.ols('log_plays ~ log_age + C(artist)',data=h).fit().params['log_age'])
out['beta_imp']=[float(np.percentile(bs,2.5)),float(np.median(bs)),float(np.percentile(bs,97.5))]
REF=np.log10(180)
t['aai']=t.log_plays-beta*(t.log_age-REF)   # log10 of 180-day-equivalent plays
host=t[t.artist!='suban']; sub=t[t.artist=='suban']
# ---------- per-artist table ----------
def gini(x):
    x=np.sort(np.asarray(x,float)); n=len(x); return (2*np.sum(np.arange(1,n+1)*x)/(n*x.sum()))-(n+1)/n
prof=pd.read_csv(R+'/profiles.csv').set_index('page')
rows=[]
for a,g in t.groupby('artist'):
    src=g.source.iloc[0]
    last=g[g.age_days<=365]
    rows.append(dict(artist=a,n=len(g),listed=int(prof.tracks_listed.get(src,np.nan)) if a!='suban' else np.nan,
      followers=prof.followers.get(src,np.nan) if a!='suban' else np.nan,
      med_plays=g.plays.median(),eq180=10**g.aai.median(),gini=gini(g.plays),
      top10=g.plays.nlargest(max(1,int(np.ceil(len(g)*0.1)))).sum()/g.plays.sum(),
      uploads_per_month=(len(g[g.age_days<=min(365,g.age_days.max())])/(min(365,g.age_days.max())/30.44)) if a!='suban' else np.nan,
      likes_per_k=1000*g.likes.sum()/g.plays.sum(),comments_per_k=1000*g.comments.sum()/g.plays.sum()))
tab=pd.DataFrame(rows).set_index('artist')
# ---------- 2. momentum: Theil-Sen slope of aai on release time ----------
mom={}
for a,g in t.groupby('artist'):
    if g.age_days.max()-g.age_days.min()<150 or len(g)<12: continue
    x=-g.age_days.values/365.25; y=g.aai.values
    s=stats.theilslopes(y,x)[0]
    boot=[]
    for i in range(1000):
        idx=rng.integers(0,len(g),len(g)); xi=x[idx]
        if np.ptp(xi)==0: continue
        # also impute ages
        lo,hi=g.age_lo.values[idx],g.age_hi.values[idx]
        ai=10**rng.uniform(np.log10(np.clip(lo,0.25,None)),np.log10(np.clip(hi,0.5,None)))
        yi=g.log_plays.values[idx]-beta*(np.log10(ai)-REF)
        boot.append(stats.theilslopes(yi,-ai/365.25)[0])
    lo,hi=np.percentile(boot,[2.5,97.5])
    mom[a]=dict(slope=s,lo=lo,hi=hi,pct=100*(10**s-1),pct_lo=100*(10**lo-1),pct_hi=100*(10**hi-1),n=len(g),span_y=np.ptp(x))
mom=pd.DataFrame(mom).T.sort_values('pct')
# ---------- 3. Syy vs suban ----------
S=t[(t.artist=='Syy')&(t.age_days<=400)]; U=sub[sub.age_days<=400]
mw=stats.mannwhitneyu(U.aai,S.aai,alternative='two-sided')
cliff=(np.sign(U.aai.values[:,None]-S.aai.values[None,:])).mean()
ratio=[]
for i in range(5000):
    ratio.append(10**(np.median(rng.choice(U.aai.values,len(U)))-np.median(rng.choice(S.aai.values,len(S)))))
out['syy_suban']=dict(n_syy=len(S),n_suban=len(U),med_syy=S.plays.median(),med_suban=U.plays.median(),
  eq_syy=10**S.aai.median(),eq_suban=10**U.aai.median(),U=mw.statistic,p=mw.pvalue,cliff=cliff,
  ratio=np.median(ratio),ratio_lo=np.percentile(ratio,2.5),ratio_hi=np.percentile(ratio,97.5))
# Syy era comparison
Sy=t[t.artist=='Syy']
eras={'3-5 years ago':Sy[Sy.age_days>=1000],'1-2 years ago':Sy[(Sy.age_days>=320)&(Sy.age_days<1000)],'last 11 months':Sy[Sy.age_days<320]}
out['syy_eras']={k:dict(n=len(v),med=v.plays.median(),eq=10**v.aai.median()) for k,v in eras.items()}
# suban host follower effect
sh=sub.dropna(subset=['host_followers'])
if len(sh)>4:
    r=stats.spearmanr(np.log10(sh.host_followers),sh.aai); out['suban_host']=dict(n=len(sh),rho=r.statistic,p=r.pvalue)
# ---------- 4. mixed model ----------
h=host.copy(); h['log_gap']=np.log10(h.gap_prev.fillna(h.gap_prev.median())+1); h['log_fol']=np.log10(h.followers)
mm=smf.mixedlm('log_plays ~ log_age + log_fol + f_collab + f_prod + f_hashtag + f_emoji + f_caps + has_genre + log_gap',h,groups=h['artist']).fit(reml=True)
coef=pd.DataFrame({'b':mm.params,'se':mm.bse,'p':mm.pvalues}).drop(['Group Var'],errors='ignore')
coef['pct']=100*(10**coef.b-1); coef['pct_lo']=100*(10**(coef.b-1.96*coef.se)-1); coef['pct_hi']=100*(10**(coef.b+1.96*coef.se)-1)
sens={}
form='log_plays ~ log_age + log_fol + f_collab + f_prod + f_hashtag + f_emoji + f_caps + has_genre + log_gap'
def prepm(d):
    d=d.copy(); d['log_gap']=np.log10(d.gap_prev.fillna(d.gap_prev.median())+1); d['log_fol']=np.log10(d.followers); return d
for nm,d in [('with dormant uploads',prepm(t_all[t_all.artist!='suban'])),('without ahst',h[h.artist!='ahst'])]:
    r=smf.mixedlm(form,d,groups=d['artist']).fit(reml=True)
    sens[nm]={k:dict(pct=100*(10**r.params[k]-1),p=r.pvalues[k]) for k in ['f_collab','f_emoji','f_prod','f_hashtag','f_caps']}
out['sens']=sens
vc=float(mm.cov_re.iloc[0,0]); resid=float(mm.scale); out['icc']=vc/(vc+resid); out['mm_n']=int(mm.nobs); out['mm_groups']=h.artist.nunique()
# ---------- 5. engagement scaling ----------
e=host[(host.likes>0)&(host.comments>0)]
el=smf.ols('np.log10(likes) ~ log_plays + C(artist)',e).fit(cov_type='cluster',cov_kwds={'groups':e.artist})
ec=smf.ols('np.log10(comments) ~ log_plays + C(artist)',e).fit(cov_type='cluster',cov_kwds={'groups':e.artist})
out['eng']=dict(like_slope=el.params['log_plays'],like_se=el.bse['log_plays'],com_slope=ec.params['log_plays'],com_se=ec.bse['log_plays'],n=len(e))
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-w,c+w
# ---------- 6. power-law tail (Clauset et al.) ----------
x=np.sort(host.drop_duplicates('track_path').plays.values.astype(float))
best=None
for xmin in np.unique(np.quantile(x,np.linspace(0.3,0.9,61))):
    tail=x[x>=xmin]; n=len(tail)
    if n<40: continue
    al=1+n/np.sum(np.log(tail/xmin))
    emp=np.arange(1,n+1)/n; th=1-(tail/xmin)**(1-al)
    D=np.max(np.abs(emp-th))
    if best is None or D<best[2]: best=(xmin,al,D,n)
xmin,alpha,D,ntail=best
out['powerlaw']=dict(xmin=xmin,alpha=alpha,alpha_se=(alpha-1)/np.sqrt(ntail),D=D,ntail=ntail,n=len(x))
# lognormal vs power law (Vuong) on tail
tail=x[x>=xmin]; lp=np.log(alpha-1)-np.log(xmin)-alpha*np.log(tail/xmin)
mu,sg=np.log(tail).mean(),np.log(tail).std()
ln_pdf=stats.lognorm.pdf(tail,sg,scale=np.exp(mu)); ln_ccdf_xmin=stats.lognorm.sf(xmin,sg,scale=np.exp(mu))
ll=np.log(ln_pdf/ln_ccdf_xmin); dlt=lp-ll; Rv=dlt.sum(); vz=Rv/(np.sqrt(len(dlt))*dlt.std()); out['vuong']=dict(R=Rv,z=vz,p=2*stats.norm.sf(abs(vz)))
# ---------- 7. cadence vs momentum ----------
cm=tab.join(mom,how='inner',rsuffix='_m').dropna(subset=['uploads_per_month'])
if len(cm)>=4:
    r=stats.spearmanr(cm.uploads_per_month,cm.pct); out['cad_mom']=dict(n=len(cm),rho=r.statistic,p=r.pvalue)
r=stats.spearmanr(tab.dropna(subset=['followers']).followers,tab.dropna(subset=['followers']).eq180); out['fol_eq']=dict(rho=r.statistic,p=r.pvalue,n=int(tab.followers.notna().sum()))
# ================= FIGURES =================
jr=np.random.default_rng(3)
def jit(d): return 10**jr.uniform(np.log10(d.age_lo.clip(lower=0.25)),np.log10(d.age_hi.clip(lower=0.5)))
def save(fig,name): fig.savefig(F+name+'.pdf'); plt.close(fig)
# Fig 1 age scatter
fig,ax=plt.subplots(figsize=(6,3.6))
o=host[host.artist!='Syy']; ax.scatter(jit(o),o.plays,s=9,c=GRAY,alpha=.55,lw=0,label='other pages')
ax.scatter(jit(Sy),Sy.plays,s=16,c=BLUE,edgecolor='white',lw=.5,label='Syy')
ax.scatter(jit(sub),sub.plays,s=16,c=ORANGE,edgecolor='white',lw=.5,label='suban (all pages)')
xx=np.logspace(np.log10(0.4),np.log10(2000),50); c0=np.median(host.log_plays-beta*host.log_age)
ax.plot(xx,10**(c0+beta*np.log10(xx)),color=INK,lw=1.4,ls='--',label=rf'pooled fit, $\hat\beta={beta:.2f}$')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('track age (days, log scale)'); ax.set_ylabel('lifetime plays (log scale)'); ax.legend(loc='lower right',fontsize=8)
save(fig,'fig_age')
# Fig 2 Syy vs suban over time: binned medians with bootstrap CI
bins=[0,90,182,365,730,1100,2000]; labs=['0-3 mo','3-6 mo','6-12 mo','1-2 yr','2-3 yr','3-5 yr']
fig,ax=plt.subplots(figsize=(6,3.2)); binres={}
for k,(d,col,lab_) in enumerate([(Sy,BLUE,'Syy'),(sub,ORANGE,'suban')]):
    d=d.copy(); d['bin']=pd.cut(d.age_days,bins,labels=range(6),include_lowest=True)
    xs,ms,los,his=[],[],[],[]
    for b,g in d.groupby('bin',observed=True):
        if len(g)<3: continue
        bb=[np.median(jr.choice(g.aai.values,len(g))) for _ in range(2000)]
        xs.append(5-int(b)+(k-0.5)*0.18); ms.append(10**np.median(g.aai)); los.append(10**np.percentile(bb,2.5)); his.append(10**np.percentile(bb,97.5))
        binres[(lab_,labs[int(b)])]=dict(n=len(g),med=10**np.median(g.aai))
    xs=np.array(xs); ax.vlines(xs,los,his,color=col,lw=2); ax.plot(xs,ms,'o-',color=col,lw=1.6,ms=6,mec='white',label=lab_)
ax.set_yscale('log'); ax.set_xticks(range(6)); ax.set_xticklabels(labs[::-1]); ax.set_xlabel('when the track was released (oldest left, newest right)')
ax.set_ylabel('median age-adjusted plays\n(180-day equivalent, 95% CI)'); ax.legend(fontsize=8); ax.grid(axis='x',visible=False)
out['bins']={f'{a}|{b}':v for (a,b),v in binres.items()}
save(fig,'fig_syy_suban')
# Fig 3 momentum forest (yearly multiplier)
fig,ax=plt.subplots(figsize=(5.4,0.3*len(mom)+0.8)); y=np.arange(len(mom))
cols=[BLUE if a=='Syy' else ORANGE if a=='suban' else INK2 for a in mom.index]
ax.hlines(y,10**mom.lo.astype(float),10**mom.hi.astype(float),color=cols,lw=2); ax.scatter(10**mom.slope.astype(float),y,c=cols,s=28,zorder=3,edgecolor='white')
ax.axvline(1,color='#c2c2c2',lw=1); ax.set_yticks(y); ax.set_yticklabels(mom.index); ax.set_xscale('log')
ax.set_xticks([0.2,0.5,1,2,5,10]); ax.set_xticklabels(['0.2x','0.5x','1x','2x','5x','10x'])
ax.set_xlabel('yearly multiplier on age-adjusted plays (95% bootstrap CI)'); ax.grid(axis='y',visible=False)
save(fig,'fig_momentum')
# Fig 4 effects
lab={'f_collab':'collab marker (x, ft, &, @)','f_prod':'producer credit in title','f_hashtag':'hashtag in title','f_emoji':'emoji in title','f_caps':'ALL-CAPS title','has_genre':'genre tag set','log_gap':'log10 gap since last upload'}
ce=coef.loc[[k for k in lab if k in coef.index]][::-1]
fig,ax=plt.subplots(figsize=(5.4,2.9)); y=np.arange(len(ce))
ax.hlines(y,ce.pct_lo,ce.pct_hi,color=INK2,lw=2); ax.scatter(ce.pct,y,c=[BLUE if p<0.05 else '#9c9c9c' for p in ce.p],s=30,zorder=3,edgecolor='white')
ax.axvline(0,color='#c2c2c2',lw=1); ax.set_yticks(y); ax.set_yticklabels([lab[k] for k in ce.index]); ax.set_xlabel('effect on plays (%), 95% CI; blue = p < 0.05'); ax.grid(axis='y',visible=False)
save(fig,'fig_effects')
# Fig 5 lorenz (Syy, suban, pooled)
fig,ax=plt.subplots(figsize=(3.4,3.2))
for d,col,lab_ in [(host,GRAY,'all pages pooled'),(Sy,BLUE,'Syy'),(sub,ORANGE,'suban')]:
    v=np.sort(d.plays.values); L=np.insert(np.cumsum(v)/v.sum(),0,0); p=np.linspace(0,1,len(L))
    ax.plot(p,L,color=col,lw=2,label=f'{lab_} (G={gini(v):.2f})')
ax.plot([0,1],[0,1],color='#c2c2c2',lw=1,ls=':'); ax.set_xlabel('share of tracks (smallest first)'); ax.set_ylabel('share of plays'); ax.legend(fontsize=7,loc='upper left')
save(fig,'fig_lorenz')
# Fig 6 ccdf + power law
fig,ax=plt.subplots(figsize=(3.4,3.2)); cc=1-np.arange(len(x))/len(x)
ax.scatter(x,cc,s=6,c=GRAY,lw=0,label='empirical CCDF'); tt=np.logspace(np.log10(xmin),np.log10(x.max()),40)
ax.plot(tt,(tail.size/len(x))*(tt/xmin)**(1-alpha),color=ORANGE,lw=2,label=rf'power law, $\hat\alpha={alpha:.2f}$')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('plays'); ax.set_ylabel(r'$P(X\geq x)$'); ax.legend(fontsize=7)
save(fig,'fig_ccdf')
# Fig 7 engagement
fig,ax=plt.subplots(figsize=(3.4,3.2)); ax.scatter(e.plays,1000*e.likes/e.plays,s=6,c=GRAY,lw=0,alpha=.7)
ax.scatter(Sy.plays,1000*Sy.likes/Sy.plays,s=10,c=BLUE,lw=0); ax.scatter(sub.plays,1000*sub.likes/sub.plays,s=10,c=ORANGE,lw=0)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('plays'); ax.set_ylabel('likes per 1,000 plays')
save(fig,'fig_engagement')
# ================= OUTPUT =================
tab.to_csv(RES+'/results_artists.csv'); mom.to_csv(RES+'/results_momentum.csv'); coef.to_csv(RES+'/results_mixed_model.csv')
json.dump(out,open(RES+'/results.json','w'),indent=1,default=float)
pd.set_option('display.width',200)
print(json.dumps(out,indent=1,default=float)); print(tab.round(2)); print(mom.round(2)); print(coef.round(3))
print(mm.summary().tables[0])
