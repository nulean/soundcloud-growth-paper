import pandas as pd, numpy as np, glob, re, os, sys
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=os.path.join(ROOT,'data')
NAMES={'syrgn':'Syy','v_o':'jirachi','trapfinessecult':'Trap Finesse Cult','viewgallery':'gallery','mas_mas':'mas',
 'stray66':'stray66','haipichu':'pichuu','ahst':'ahst','akoge':'akoge','amourakyn':'kynlary','axxturel':'axxturel','zaioni':'zai'}
prof=pd.concat([pd.read_csv(f) for f in glob.glob(R+'/raw/profile_*.csv')]).set_index('page')
rows=[]
for f in glob.glob(R+'/raw/tracks_*.csv'):
    d=pd.read_csv(f,dtype=str); src=os.path.basename(f)[7:-4]; d['source']=src; rows.append(d)
t=pd.concat(rows,ignore_index=True)
# age intervals in days: (lo, mid, hi)
def age(s):
    s=re.sub(r'^Posted\s+','',str(s)).strip()
    m=re.match(r'(an?|\d+)\s+(hour|day|month|year)s?\s+ago',s)
    if not m: return (np.nan,)*3
    n=1 if m.group(1) in('a','an') else int(m.group(1)); u=m.group(2)
    if u=='hour': return (n/24,n/24,(n+1)/24)
    if u=='day': return (max(n-0.5,0),n,n+0.5)
    if u=='month':
        lo=26 if n==1 else (n-0.5)*30.44; hi=(n+0.5)*30.44 if n<11 else 335
        return (lo,n*30.44,hi)
    if u=='year':
        lo=320 if n==1 else (n-0.5)*365.25; hi=548 if n==1 else (n+0.5)*365.25
        return (lo,n*365.25,hi)
A=t.posted.map(age); t['age_lo']=[a[0] for a in A]; t['age_days']=[a[1] for a in A]; t['age_hi']=[a[2] for a in A]
for c in ['plays','likes','reposts','comments']:
    t[c]=pd.to_numeric(t[c],errors='coerce')
# hidden zero for likes/reposts/comments when plays exist
for c in ['likes','reposts','comments']:
    t.loc[t.plays.notna()&t[c].isna(),c]=0
ttl=t.title.fillna('').str.lower()
t['f_collab']=ttl.str.contains(r'(?:\bx\b|\bft\b|\bft\.|\bfeat|\bw/|\s&\s|\s\+\s|@)',regex=True)
t['f_prod']=ttl.str.contains(r'\bpro?d\b|\bprd\b|\bprod\.|produced',regex=True)
t['f_hashtag']=t.title.fillna('').str.contains('#')
t['f_emoji']=t.title.fillna('').map(lambda s:any(ord(ch)>0x2000 for ch in s))
t['f_caps']=t.title.fillna('').map(lambda s: sum(c.isupper() for c in s)>0.6*max(1,sum(c.isalpha() for c in s)) and sum(c.isalpha() for c in s)>3)
t['f_brackets']=t.title.fillna('').str.contains(r'[\*\(\[]',regex=True)
t['title_len']=t.title.fillna('').str.len()
t['has_genre']=t.genre.notna()
# artist unit
t['artist']=t.source.map(NAMES)
t['host']=t.page.str.strip('/')
t['followers']=t.source.map(prof.followers)
# suban unit: any track with 'suban' in title, from any file
sub=t[ttl.str.contains('suban')].copy()
sub['artist']='suban'; sub['followers']=np.nan
sub['host_followers']=sub.host.map(prof.followers)
sub=sub.drop_duplicates('track_path')
t=t[t.source!='search_suban']
t=pd.concat([t,sub],ignore_index=True)
t['dup_suban']=t.track_path.duplicated(keep=False)
t=t[t.plays.notna()&(t.plays>0)&t.age_days.notna()].copy()
t['age_days']=t.age_days.clip(lower=0.5); t['age_lo']=t.age_lo.clip(lower=0.25)
t['log_plays']=np.log10(t.plays); t['log_age']=np.log10(t.age_days)
# release gap within page (by mid age), days since previous upload on same page
t=t.sort_values(['source','age_days'])
t['gap_prev']=t.groupby('source').age_days.diff(-1).abs()  # placeholder
gaps=[]
for s,g in t.groupby('source'):
    g=g.sort_values('age_days',ascending=False); gp=g.age_days.diff(-1)*-1
    gaps.append((g.age_days - g.age_days.shift(1)).abs())
t['gap_prev']=pd.concat(gaps)
t.to_csv(R+'/clean_tracks.csv',index=False)
prof.to_csv(R+'/profiles.csv')
print(t.groupby('artist').agg(n=('plays','size'),med=('plays','median'),tot=('plays','sum'),oldest=('age_days','max')).sort_values('med'))
print(t[['f_collab','f_prod','f_hashtag','f_emoji','f_caps']].mean())
