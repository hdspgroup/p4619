from pathlib import Path
from dataclasses import dataclass, asdict, replace
from collections import Counter
import hashlib,json,re,shutil,tempfile,time,warnings
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer


@dataclass(frozen=True)
class Config:
    mode: str='INDEPENDIENTES' # CONSECUTIVOS, INDEPENDIENTES, TODOS_VALIDOS
    qc_q_max: float=20.0
    pair_q_max: float=5.0
    current_min_a: float=0.010
    current_max_a: float|None=3.0
    min_good_fraction: float=0.50
    min_good_receivers: int=2
    current_scale: float=1.0
    voltage_scale: float=1.0
    polarity: float=-1.0
    channel_limit_v: float|None=8.6 # límite nominal del receptor, no ΔV
    min_channel_abs_v: float=0.0 # opcional: voltaje individual respecto a tierra
    min_dv_v: float=0.001 # piso operativo, NO ruido medido
    min_abs_g: float=1e-10
    max_abs_k_m: float|None=None
    rho_min: float=0.0
    rho_max: float=1000.0
    rho_range_enabled: bool=True
    manual_excluded: tuple=()
    disabled_excluded: tuple=()
    electrode_bad_q_fraction: float=0.90
    electrode_min_samples: int=10
    electrode_policy: str='warn' # warn / exclude_confirmed (Q persistente + último Bad)
    reciprocal_enabled: bool=True
    reciprocal_warn_pct: float=10.0
    reciprocal_reject_pct: float=20.0
    reciprocal_abs_tolerance_v: float=0.001 # por cada inyección; supuesto conservador
    repeat_enabled: bool=True
    repeat_reject_pct: float=20.0
    position_sigma_m: float|None=None # solo si se conoce la incertidumbre horizontal
    geo_warn_pct: float=10.0
    geo_reject_pct: float=20.0
    geo_policy: str='warn' # warn / reject; depende de position_sigma_m supuesto
    mad_enabled: bool=True
    mad_k: int=25
    mad_min_neighbors: int=12
    mad_radius: float=3.0 # distancia adimensional en espacio de características
    mad_threshold: float=3.5
    mad_scale_floor: float=0.05 # dex; evita MAD ~0
    mad_policy: str='corroborated' # warn / corroborated / reject
    quarantine_enabled: bool=True
    quarantine_raw_rec_pct: float=100.0
    quarantine_mad_extreme: float=6.0
    quarantine_snr_max: float=2.0
    min_sigma_r: float=1e-6
    save_full_candidates: bool=True
    plot_max_points: int=30000

    def validate(self):
        if self.mode not in ('CONSECUTIVOS','INDEPENDIENTES','TODOS_VALIDOS'): raise ValueError('Modo inválido')
        if self.electrode_policy not in ('warn','exclude_confirmed') or self.geo_policy not in ('warn','reject') or self.mad_policy not in ('warn','corroborated','reject'): raise ValueError('Política inválida')
        if not (0<self.pair_q_max<=self.qc_q_max and 0<self.min_good_fraction<=1 and self.min_good_receivers>=2): raise ValueError('QC inválido')
        if not (self.current_min_a>0 and self.current_scale>0 and self.voltage_scale>0 and self.polarity in (-1,1)): raise ValueError('Escalas/polaridad inválidas')
        if not (0<=self.rho_min<self.rho_max and not np.isnan(self.rho_max) and self.min_abs_g>0): raise ValueError('Rango/G inválido')
        if not (0<=self.reciprocal_warn_pct<=self.reciprocal_reject_pct<=200 and 0<=self.repeat_reject_pct<=200 and 0<=self.geo_warn_pct<=self.geo_reject_pct): raise ValueError('Umbrales inválidos')
        if not (self.mad_k>=self.mad_min_neighbors>=3 and self.mad_radius>0 and self.mad_scale_floor>0 and self.mad_threshold>0): raise ValueError('MAD inválido')
        for x in (self.current_max_a,self.channel_limit_v,self.max_abs_k_m,self.position_sigma_m):
            if x is not None and (not np.isfinite(x) or x<=0): raise ValueError('Límite opcional inválido')
        if min(self.min_channel_abs_v,self.min_dv_v,self.reciprocal_abs_tolerance_v)<0 or self.min_sigma_r<=0: raise ValueError('Pisos inválidos')
        if not (0<=self.electrode_bad_q_fraction<=1 and self.electrode_min_samples>=1 and self.plot_max_points>=1): raise ValueError('Parámetros de electrodo/figura inválidos')
        if self.current_max_a is not None and self.current_max_a<self.current_min_a: raise ValueError('Rango I inválido')
        if not (0 < self.quarantine_raw_rec_pct < 200): raise ValueError("Umbral cuarentena inválido")
        if not (self.quarantine_mad_extreme > self.mad_threshold and self.quarantine_snr_max > 0): raise ValueError("MAD extremo/SNR inválido")
        return self

# Diagnóstico previo y resolución de parámetros por levantamiento.
@dataclass(frozen=True)
class UserConfig:
    mode: str='INDEPENDIENTES'
    q_max: float|None=None
    current_ma: float|None=None
    voltage_mv: float|None=None
    rho_range: tuple|None=(0.,2000.)
    excluded: tuple=()
    detect_disabled: bool=True
    position_m: float|None=None
    advanced: tuple=()




def read_text(path):
    b=Path(path).read_bytes()
    try: return b.decode('utf-8-sig')
    except UnicodeDecodeError: return b.decode('cp1252')

def leer_iv(path):
    lines=read_text(path).splitlines()
    def marker(s):
        matches=[i for i,l in enumerate(lines) if l.strip()==s]
        if len(matches)!=1: raise ValueError(f'Encabezado IV ausente/ambiguo: {s}')
        return matches[0]
    def content(i):
        while i<len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith('#')): i+=1
        return i
    pos=content(marker('%Electrodes Positions:')+1)
    n=int(lines[pos].strip())
    if n!=96: raise ValueError(f'Este backend está validado para 96 electrodos; recibido {n}')
    loc=np.array([list(map(float,lines[i].split())) for i in range(pos+1,pos+1+n)])
    if loc.shape!=(n,4) or not np.isfinite(loc).all() or not np.array_equal(np.sort(loc[:,0]),np.arange(1,n+1)): raise ValueError('IDs/coordenadas IV inválidos')
    start=marker('%All survey I and V data:')+1
    header=' '.join(lines[pos+n+1:content(start)]).lower()
    if not ('zz-u96-1' in lines[0].lower() and re.search(r'v1\s+v2\s+v3',header)):
        raise ValueError('Orden de canales no reconocido; comprobar versión de IV antes de procesar')
    rows=[]
    for i,l in enumerate(lines[start:],start+1):
        if not l.strip() or l.lstrip().startswith('#'): continue
        vals=list(map(float,l.split()))
        if len(vals)!=n+4: raise ValueError(f'IV línea {i}: {len(vals)} columnas, esperado {n+4}')
        rows.append(vals)
    iv=np.asarray(rows,float)
    if iv.ndim!=2 or not len(iv) or len(iv)!=int(lines[content(marker('%Number of AB pairs:')+1)]): raise ValueError('Cantidad de inyecciones IV inválida')
    if not np.isfinite(iv[:,:3]).all() or not np.equal(iv[:,:3],np.floor(iv[:,:3])).all(): raise ValueError('IDs IV no enteros')
    s,a,b=iv[:,:3].astype(int).T
    if len(set(s))!=len(s) or np.any(s<=0) or np.any((a<1)|(a>n)) or np.any((b!=-1)&((b<1)|(b>n))) or np.any(a==b): raise ValueError('SERIAL/A/B IV inválido')
    meta={}
    for key in ('%Survey Date And Time:','%Survey Voltage(V):','%Survey Current Period (second):','%Survey type (R(=0) or R+IP(=1)):'):
        if any(l.strip()==key for l in lines): meta[key]=lines[marker(key)+1].strip()
    return iv,n,loc,meta

def leer_q(path,iv,n):
    lookup={}
    for i,l in enumerate(read_text(path).splitlines(),1):
        if not l.strip() or l.lstrip().startswith('#'): continue
        v=np.asarray(list(map(float,l.split())),float)
        if len(v)!=n+4 or not np.isfinite(v[:3]).all() or not np.equal(v[:3],np.floor(v[:3])).all(): raise ValueError(f'Q línea {i} inválida')
        key=tuple(v[:3].astype(int))
        if key in lookup: raise ValueError(f'Q duplicado {key}')
        lookup[key]=v[3:]
    keys=[tuple(x) for x in iv[:,:3].astype(int)]
    if set(keys)!=set(lookup): raise ValueError('IV y Q no coinciden por SERIAL/A/B')
    q=np.array([lookup[k] for k in keys]); return q[:,1:],q[:,0] # primera variable Q no interpretada

def leer_kml(path,n):
    root=ET.parse(path).getroot(); ns={'k':'http://www.opengis.net/kml/2.2'}
    pts={}; labels={}; prefixes=set(); ignored=[]
    # Las etiquetas de inicio/fin son descriptivas; el ID físico permanece intacto.
    pattern=re.compile(r'(?:(?:INICIO|FIN)[\s_-]+)?(?:(S\d+)[_-])?E(\d+)',re.I)
    for pm in root.findall('.//k:Placemark',ns):
        name=pm.findtext('k:name',default='',namespaces=ns).strip()
        coords=pm.findall('.//k:Point/k:coordinates',ns)
        if not coords: continue  # rutas y polígonos no son electrodos
        match=pattern.fullmatch(name)
        if not match:
            ignored.append(name or '(sin nombre)'); continue
        i=int(match[2]); prefixes.add((match[1] or '').upper())
        if i in pts: raise ValueError(f'KML {Path(path).name}: electrodo E{i} duplicado ({labels[i]!r}, {name!r})')
        if len(coords)!=1 or not coords[0].text: raise ValueError(f'KML {Path(path).name}: coordenada ambigua para {name!r}')
        values=coords[0].text.strip().split()
        if len(values)!=1 or len(values[0].split(',')) not in (2,3): raise ValueError(f'KML {Path(path).name}: coordenada inválida para {name!r}')
        try: v=tuple(map(float,values[0].split(',')[:2]))
        except ValueError as exc: raise ValueError(f'KML {Path(path).name}: coordenada inválida para {name!r}') from exc
        pts[i]=v; labels[i]=name
    expected=set(range(1,n+1)); missing=sorted(expected-set(pts)); extra=sorted(set(pts)-expected)
    if missing or extra or len(prefixes)!=1:
        raise ValueError(f'KML {Path(path).name}: se requieren {n} IDs únicos de una sola serpentina. '
                         f'Reconocidos: {len(pts)}; faltantes: {missing}; fuera de rango: {extra}; '
                         f'prefijos: {sorted(prefixes)}; etiquetas no reconocidas: {ignored[:20]}')
    ll=np.array([pts[i] for i in range(1,n+1)])
    if not np.isfinite(ll).all() or np.any(abs(ll[:,0])>180) or np.any(abs(ll[:,1])>90): raise ValueError('KML lon/lat inválidas')
    x,y=Transformer.from_crs(4326,9377,always_xy=True).transform(*ll.T)
    xyz=np.column_stack((x,y,np.zeros(n)))
    if not np.isfinite(xyz).all() or len(set(map(tuple,xyz)))!=n: raise ValueError('KML repetido/no finito')
    return xyz,ll,[labels[i] for i in range(1,n+1)]

def leer_elec(path,n):
    cols=['CHECK','COMMON','ELECTRODO','CURRENT_A','RESISTANCE_OHM','STATE']
    if path is None: return pd.DataFrame(columns=cols)
    rows=[]; check=None; common=None
    for line in read_text(path).splitlines():
        m=re.search(r'\*+\s*Electrode checking\s+(\d+)',line,re.I)
        if m: check=int(m[1]); common=None; continue
        m=re.search(r'Common electrode no\.\s*:\s*(\d+)',line,re.I)
        if m: common=int(m[1]); continue
        parts=line.split()
        if check is None or common is None or len(parts)<5 or not parts[0].isdigit() or not parts[1].isdigit(): continue
        state=parts[-1].lower()
        if state not in ('good','bbb bad','bbbbad','bad','unused') and not state.endswith('bad'): continue
        e=int(parts[1]); val=float(parts[3]); cur=float(parts[2]); state='Bad' if state.endswith('bad') else state.title()
        if not (1<=e<=n and 1<=common<=n): raise ValueError('elec_check ID fuera de rango')
        if e==common: state='Reference' # no es evidencia de deshabilitación
        rows.append((check,common,e,cur,val,state))
    df=pd.DataFrame(rows,columns=cols)
    if df.empty or df.duplicated(['CHECK','ELECTRODO']).any(): raise ValueError('elec_check vacío/duplicado')
    if not df.groupby('CHECK').size().eq(n).all(): raise ValueError('elec_check prueba incompleta')
    return df

def leer_log(path,iv):
    cols=['SERIAL_NO','A_ID','B_ID','TIME','TX_V_LOG']
    if path is None: return pd.DataFrame(columns=cols)
    rows=[]
    for l in read_text(path).splitlines():
        m=re.search(r'TIME:\s*(.*?)\s*,\s*AB positions:\s*(\d+)\s+(\d+)\s+(-?\d+)\s+([\d.]+)\s*V',l,re.I)
        if m: rows.append((int(m[2]),int(m[3]),int(m[4]),m[1],float(m[5])))
    df=pd.DataFrame(rows,columns=cols)
    if df.empty or df.duplicated(cols[:3]).any(): raise ValueError('LOG vacío/duplicado')
    if set(map(tuple,df[cols[:3]].to_numpy()))!=set(map(tuple,iv[:,:3].astype(int))): raise ValueError('LOG no coincide con IV')
    return df

@dataclass(frozen=True)
class JobInput:
    job:int
    iv:Path
    q:Path
    kml:Path
    elec_check:Path|None=None
    log:Path|None=None

def identificar_archivos(paths):
    paths=[Path(p) for p in paths]; found={}; kml=[]; jobs=set()
    for p in paths:
        if p.suffix.lower()=='.kml': kml.append(p); continue
        m=re.fullmatch(r'Job[-_ ]?(\d+)[_-](IV|Q|elec_check|log)(?:\s*\(\d+\))*\.txt',p.name,re.I)
        if not m: continue
        job=int(m[1]); typ=m[2].lower(); jobs.add(job)
        if typ in found: raise ValueError(f'Duplicado {typ}')
        found[typ]=p
    if len(jobs)!=1 or not {'iv','q'}<=found.keys() or len(kml)!=1: raise ValueError('Seleccionar IV, Q y un KML del mismo Job; opcionales elec_check y log')
    return JobInput(jobs.pop(),found['iv'],found['q'],kml[0],found.get('elec_check'),found.get('log'))

def instrumental(iv,q,q_extra,check,log,cfg):
    n=q.shape[1]; s,a,b=iv[:,:3].astype(int).T; I=iv[:,3]*cfg.current_scale; raw=iv[:,4:]; v=raw*cfg.voltage_scale
    ids=np.arange(1,n+1); source=(ids==a[:,None])|(ids==b[:,None]); structural=~source & np.isfinite(v)&(raw!=99)&(raw!=-98)
    saturation=np.zeros_like(structural) if cfg.channel_limit_v is None else abs(v)>=cfg.channel_limit_v
    voltage_low=abs(v)<cfg.min_channel_abs_v
    qgood=np.isfinite(q)&(q>=0)&(q<=cfg.qc_q_max)
    chan=structural & ~saturation & ~voltage_low & qgood
    current_ok=np.isfinite(I)&(abs(I)>=cfg.current_min_a)
    if cfg.current_max_a is not None: current_ok &= abs(I)<=cfg.current_max_a
    eligible_source=current_ok&(b!=-1)
    considered=structural & eligible_source[:,None] & np.isfinite(q)&(q>=0)
    counts=considered.sum(0); qbad=(considered&(q>cfg.pair_q_max)).sum(0)
    qfrac=np.divide(qbad,counts,out=np.full(n,np.nan),where=counts>0)
    elec=pd.DataFrame({'ELECTRODO':ids,'Q_EVALUATED':counts,'Q_BAD_COUNT':qbad,'Q_BAD_FRACTION':qfrac})
    last=check[check.CHECK==check.CHECK.max()].set_index('ELECTRODO') if not check.empty else pd.DataFrame()
    for name,col in [('LAST_CHECK_STATE','STATE'),('LAST_CHECK_R_OHM','RESISTANCE_OHM')]:
        elec[name]=elec.ELECTRODO.map(last[col]) if not last.empty else ('Not_evaluated' if col=='STATE' else np.nan)
    tested=check[check.STATE.isin(['Good','Bad'])]
    rates=tested.assign(bad=tested.STATE.eq('Bad')).groupby('ELECTRODO').bad.agg(['mean','count']) if len(tested) else pd.DataFrame(columns=['mean','count'])
    elec['CHECK_BAD_FRACTION']=elec.ELECTRODO.map(rates['mean']); elec['CHECK_EVALUATED']=elec.ELECTRODO.map(rates['count']).fillna(0).astype(int)
    persistent=(counts>=cfg.electrode_min_samples)&(qfrac>=cfg.electrode_bad_q_fraction)
    check_bad=elec.LAST_CHECK_STATE.eq('Bad').to_numpy()
    suspect=(persistent|check_bad)
    manual=np.isin(ids,cfg.manual_excluded)
    if not set(cfg.manual_excluded)<=set(ids): raise ValueError('Electrodos excluidos fuera del rango')
    disabled=np.isin(ids,cfg.disabled_excluded)
    excluded=manual|disabled|((persistent&check_bad) if cfg.electrode_policy=='exclude_confirmed' else False)
    elec['SUSPECT']=suspect; elec['EXCLUDED']=excluded
    ev=electrode_evidence(iv,check,n)
    for col in ev.columns[1:]: elec[col]=ev[col]
    elec['ESTADO_OPERATIVO']=np.select([manual,disabled,ev.CONFLICTO_UNUSED_AB,ev.DESACTIVADO_CONFIRMADO,suspect,elec.LAST_CHECK_STATE.eq('Good')],['EXCLUIDO_MANUAL','DESACTIVADO','CONFLICTO_UNUSED_AB','UNUSED_NO_EXCLUIDO','SOSPECHOSO','OPERATIVO'],default='SIN_CONFIRMACION')
    chan &= ~excluded[None,:]
    frac=chan.sum(1)/np.maximum((~source&~excluded[None,:]).sum(1),1)
    qcinj=current_ok&(chan.sum(1)>=cfg.min_good_receivers)&(frac>=cfg.min_good_fraction)
    source_excluded=excluded[a-1]|((b!=-1)&excluded[np.maximum(b-1,0)])
    inj_ok=qcinj&(b!=-1)&~source_excluded
    rec_ok=chan&(q<=cfg.pair_q_max)&~excluded[None,:]
    inj_ok &= rec_ok.sum(1)>=2
    inj=pd.DataFrame({'SERIAL_NO':s,'A_ID':a,'B_ID':b,'CURRENT_A':I,'Q_EXTRA_RAW':q_extra,'GOOD_FRACTION':frac,'GOOD_RECEIVERS':chan.sum(1),'PAIR_RECEIVERS':rec_ok.sum(1),'CURRENT_OK':current_ok,'QC_INITIAL':qcinj,'REMOTE_B':b==-1,'SOURCE_EXCLUDED':source_excluded,'INJECTION_OK':inj_ok})
    if len(log): inj=inj.merge(log,on=['SERIAL_NO','A_ID','B_ID'],how='left',validate='one_to_one')
    channels=pd.DataFrame({'SERIAL_NO':np.repeat(s,n),'ELECTRODO':np.tile(ids,len(iv)),'V_RAW':raw.ravel(),'V_VOLTS':v.ravel(),'Q':q.ravel(),'SOURCE':source.ravel(),'STRUCTURAL_OK':structural.ravel(),'POSSIBLE_SATURATION':(saturation&structural).ravel(),'LOW_CHANNEL_V':(voltage_low&structural).ravel(),'Q_OK':qgood.ravel(),'PAIR_CHANNEL_OK':rec_ok.ravel(),'INJECTION_OK':np.repeat(inj_ok,n)})
    return inj,channels,elec,rec_ok

def geometry(xyz,a,b,m,n,position_sigma_m):
    A,B,M,N=xyz[a],xyz[b],xyz[m],xyz[n]
    def term(u,v):
        d=u-v; r=np.linalg.norm(d,axis=-1); return 1/r,-d[...,:2]/r[...,None]**3
    am,dam=term(A,M); an,dan=term(A,N); bm,dbm=term(B,M); bn,dbn=term(B,N)
    g=(am-an-bm+bn)/(2*np.pi)
    grad2=np.sum((dam-dan)**2+(-dbm+dbn)**2+(-dam+dbm)**2+(dan-dbn)**2,axis=-1)/(2*np.pi)**2
    sg=np.full_like(g,np.nan) if position_sigma_m is None else position_sigma_m*np.sqrt(grad2)
    return g,sg

def geometry_condition(xyz,a,b,m,n,g):
    A,B,M,N=xyz[a],xyz[b],xyz[m],xyz[n]
    total=sum(1/np.linalg.norm(u-v,axis=-1) for u,v in ((A,M),(A,N),(B,M),(B,N)))
    with np.errstate(divide="ignore",invalid="ignore"):
        return total/(2*np.pi*abs(g))

def generar_candidatos(iv,q,xyz,inj,elec,rec_ok,cfg,progress=None):
    pieces=[]; rows=np.flatnonzero(inj.INJECTION_OK.to_numpy()); suspect=elec.SUSPECT.to_numpy(); coords=xyz-xyz.min(axis=0)
    for jj,j in enumerate(rows):
        serial,a,b=iv[j,:3].astype(int); a-=1; b-=1
        rec=np.flatnonzero(rec_ok[j]); u,v=np.triu_indices(len(rec),1); m,n=rec[u],rec[v]
        if len(m):
            g,sg=geometry(coords,a,b,m,n,cfg.position_sigma_m)
            I=inj.CURRENT_A.iloc[j]; vm,vn=iv[j,4+m],iv[j,4+n]; dv=cfg.polarity*cfg.voltage_scale*(vm-vn); R=dv/I
            with np.errstate(divide='ignore',invalid='ignore'):
                rho=R/g; K=1/g; ge=100*sg/abs(g)
            pieces.append(pd.DataFrame({'ROW':j,'SERIAL_NO':serial,'A_ID':a+1,'B_ID':b+1,'M_ID':m+1,'N_ID':n+1,
                'CURRENT_A':I,'V_M_RAW':vm,'V_N_RAW':vn,'VMN_VOLTS':dv,'DOBS_V_PER_A':R,'GEOMETRIC_G_1_PER_M':g,'GEOMETRIC_K_M':K,
                'RHO_A_OHM_M_DIAG':rho,'Q_M':q[j,m],'Q_N':q[j,n],'Q_PAIR_MAX':np.maximum(q[j,m],q[j,n]),
                'G_CANCELLATION_INDEX':geometry_condition(coords,a,b,m,n,g),
                'MN_DISTANCE_M':np.linalg.norm(coords[m]-coords[n],axis=1),'SIGMA_G_1_PER_M':sg,'G_ERROR_PCT':ge,
                'ELECTRODE_WARN':suspect[a]|suspect[b]|suspect[m]|suspect[n]}))
        if progress: progress('Construcción ABMN',jj+1,len(rows))
    if not pieces:
        ints=['ROW','SERIAL_NO','A_ID','B_ID','M_ID','N_ID']; floats=['CURRENT_A','V_M_RAW','V_N_RAW','VMN_VOLTS','DOBS_V_PER_A','GEOMETRIC_G_1_PER_M','GEOMETRIC_K_M','RHO_A_OHM_M_DIAG','Q_M','Q_N','Q_PAIR_MAX','G_CANCELLATION_INDEX','MN_DISTANCE_M','SIGMA_G_1_PER_M','G_ERROR_PCT']
        return pd.DataFrame({**{k:pd.Series(dtype='int64') for k in ints},**{k:pd.Series(dtype='float64') for k in floats},'ELECTRODE_WARN':pd.Series(dtype='bool')})
    return pd.concat(pieces,ignore_index=True)


def electrode_evidence(iv,check,n):
    ids=np.arange(1,n+1); a,b=iv[:,1:3].astype(int).T
    last=check[check.CHECK==check.CHECK.max()].set_index('ELECTRODO') if len(check) else pd.DataFrame()
    state=np.array([last.STATE.get(i,'Not_evaluated') for i in ids],object) if len(last) else np.full(n,'Not_evaluated',object)
    ac=np.bincount(a,minlength=n+1)[1:]; bc=np.bincount(b[b>0],minlength=n+1)[1:]
    unused=state=='Unused'; conflict=unused&((ac+bc)>0)
    return pd.DataFrame({'ELECTRODO':ids,'ESTADO_CHEQUEO':state,'A_REGISTRADO':ac,'B_REGISTRADO':bc,'DESACTIVADO_CONFIRMADO':unused&~conflict,'CONFLICTO_UNUSED_AB':conflict})


def pilot_comparisons(iv,q,excluded):
    # Una comparación por par recíproco de inyecciones. Si AB se repite,
    # también se compara cada repetición con la primera, sin duplicar sentidos.
    n=q.shape[1]; a,b=iv[:,1:3].astype(int).T; I=iv[:,3]; V=iv[:,4:]; ids=np.arange(1,n+1)
    usable=np.isfinite(I)&(abs(I)>0)&(abs(I)<=3)&(b>0)&~np.isin(a,excluded)&~np.isin(b,excluded)
    valid=(ids!=a[:,None])&(ids!=b[:,None])&~np.isin(ids,excluded)&np.isfinite(V)&(abs(V)<8.6)&np.isfinite(q)&(q>=0)
    groups={}
    for j in np.flatnonzero(usable): groups.setdefault(tuple(sorted((a[j],b[j]))),[]).append(j)
    rows=[]; keys=list(groups)
    for u,key in enumerate(keys):
        j=groups[key][0]; A,B=key; signj=1 if a[j]==A else -1
        for other in keys[u+1:]:
            if len(set(key+other))!=4: continue
            k=groups[other][0]; M,N=other; signk=1 if a[k]==M else -1
            if not (valid[j,M-1] and valid[j,N-1] and valid[k,A-1] and valid[k,B-1]): continue
            dv1=(V[j,M-1]-V[j,N-1])*signj; dv2=(V[k,A-1]-V[k,B-1])*signk
            r1=dv1/I[j]; r2=dv2/I[k]; den=abs(r1)+abs(r2)
            if den>0: rows.append((j,k,min(abs(I[j]),abs(I[k]))*1000,min(abs(dv1),abs(dv2))*1000,max(q[j,M-1],q[j,N-1],q[k,A-1],q[k,B-1]),200*abs(r1-r2)/den,'RECIPROCAL'))
        for k in groups[key][1:]:
            rec=np.flatnonzero(valid[j]&valid[k]); m,nr=np.triu_indices(len(rec),1); m,nr=rec[m],rec[nr]
            signk=1 if a[k]==A else -1; dv1=(V[j,m]-V[j,nr])*signj; dv2=(V[k,m]-V[k,nr])*signk
            r1=dv1/I[j]; r2=dv2/I[k]; den=abs(r1)+abs(r2); ok=den>0
            rows.extend(zip(np.full(ok.sum(),j),np.full(ok.sum(),k),np.full(ok.sum(),min(abs(I[j]),abs(I[k]))*1000),np.minimum(abs(dv1[ok]),abs(dv2[ok]))*1000,np.maximum.reduce([q[j,m[ok]],q[j,nr[ok]],q[k,m[ok]],q[k,nr[ok]]]),200*abs(r1[ok]-r2[ok])/den[ok],['REPEAT']*ok.sum()))
    return pd.DataFrame(rows,columns=['ROW1','ROW2','I_MIN_MA','DV_MIN_MV','Q_MAX','ERROR_PCT','TYPE'])


def stats_vector(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    vals=np.percentile(x,[0,5,25,50,75,95,100]).tolist() if len(x) else [np.nan]*7
    return dict(N=len(x),**dict(zip(['MIN','P05','P25','MEDIANA','P75','P95','MAX'],vals)))


def resolve_config(iv,q,check,xyz,user):
    n=q.shape[1]; ev=electrode_evidence(iv,check,n)
    manual=tuple(user.excluded)
    if not set(manual)<=set(range(1,n+1)): raise ValueError('IDs excluidos fuera del rango')
    auto=tuple(ev.loc[ev.DESACTIVADO_CONFIRMADO,'ELECTRODO']) if user.detect_disabled else ()
    excluded=tuple(sorted(set(manual)|set(auto)))
    pilot=pilot_comparisons(iv,q,excluded)
    # Criterios de operación conservadores: no equivalen a especificaciones de precisión.
    # Se elige el umbral menos restrictivo con mediana <=10% y P80 <=30%,
    # soporte >=60 comparaciones y >=20 inyecciones distintas. Si no, respaldo explícito.
    tests=[]; decisions=[]
    def evaluate(f):
        return (len(f),len(set(f.ROW1)|set(f.ROW2)),float(f.ERROR_PCT.median()) if len(f) else np.nan,float(f.ERROR_PCT.quantile(.8)) if len(f) else np.nan)
    def choose(name,col,grid,manual_value,fallback,base,upper=False):
        if manual_value is not None:
            val=float(manual_value)
            if not np.isfinite(val) or val<0 or (name!='ΔV mínima (mV)' and val==0): raise ValueError(f'Umbral inválido: {name}')
            decisions.append(dict(PARAMETRO=name,VALOR=val,ORIGEN='MANUAL',CRITERIO='Valor indicado por usuario')); return val
        selected=None
        for t in grid:
            f=base[base[col]<=t] if upper else base[base[col]>=t]
            count,sources,med,p80=evaluate(f); passed=count>=60 and sources>=20 and med<=10 and p80<=30
            tests.append(dict(PARAMETRO=name,UMBRAL=t,N=count,INYECCIONES=sources,MEDIANA_ERROR_PCT=med,P80_ERROR_PCT=p80,ACEPTABLE=passed))
            if passed and selected is None: selected=t
        val=float(fallback if selected is None else selected)
        decisions.append(dict(PARAMETRO=name,VALOR=val,ORIGEN='RESPALDO_OPERATIVO' if selected is None else 'EMPIRICO',CRITERIO='Sin soporte o concordancia suficiente' if selected is None else 'Mediana ≤10%, P80 ≤30%, ≥60 comparaciones y ≥20 inyecciones'))
        return val
    # Mantener referencia de señal inicial y resolver condicionalmente cada umbral.
    qv=choose('Q máximo','Q_MAX',[20,15,10,8,5,3],user.q_max,5,pilot[(pilot.I_MIN_MA>=(user.current_ma if user.current_ma is not None else 10))&(pilot.DV_MIN_MV>=(user.voltage_mv if user.voltage_mv is not None else 1))],True)
    dv_ref=user.voltage_mv if user.voltage_mv is not None else 1.
    im=choose('Corriente mínima (mA)','I_MIN_MA',[1,2,5,10,20,50],user.current_ma,10,pilot[(pilot.Q_MAX<=qv)&(pilot.DV_MIN_MV>=dv_ref)])
    dv=choose('ΔV mínima (mV)','DV_MIN_MV',[.1,.25,.5,1,2,5],user.voltage_mv,1,pilot[(pilot.Q_MAX<=qv)&(pilot.I_MIN_MA>=im)])
    f=pilot[(pilot.Q_MAX<=qv)&(pilot.I_MIN_MA>=im)&(pilot.DV_MIN_MV>=dv)]
    count,sources,med,p80=evaluate(f); warn,reject=10.,20.; origin='RESPALDO_OPERATIVO'
    if count>=60 and sources>=20:
        scale=1.4826*float(np.median(abs(f.ERROR_PCT-med)))
        warn=float(np.clip(med+1.5*scale,8,15)); reject=float(np.clip(med+3*scale,15,30)); origin='EMPIRICO_ACOTADO'
    for name,value in [('Reciprocidad aviso (%)',warn),('Reciprocidad rechazo (%)',reject)]: decisions.append(dict(PARAMETRO=name,VALOR=value,ORIGEN=origin,CRITERIO='Mediana + múltiplo MAD robusto, acotado; no error verdadero'))
    cfg=Config(mode=user.mode,pair_q_max=qv,qc_q_max=max(20.,qv),current_min_a=im/1000,min_dv_v=dv/1000,reciprocal_abs_tolerance_v=dv/1000,reciprocal_warn_pct=warn,reciprocal_reject_pct=reject,repeat_reject_pct=reject,rho_range_enabled=user.rho_range is not None,rho_min=user.rho_range[0] if user.rho_range else 0.,rho_max=user.rho_range[1] if user.rho_range else 1000.,manual_excluded=manual,disabled_excluded=auto,position_sigma_m=user.position_m).validate()
    advanced=dict(user.advanced)
    allowed={'reciprocal_warn_pct','reciprocal_reject_pct','repeat_reject_pct','mad_threshold','min_good_fraction','geo_warn_pct','geo_reject_pct','quarantine_enabled','quarantine_raw_rec_pct','quarantine_mad_extreme','quarantine_snr_max'}
    if not set(advanced)<=allowed: raise ValueError(f'Ajustes avanzados no admitidos: {set(advanced)-allowed}')
    if any(not np.isfinite(float(v)) for v in advanced.values()): raise ValueError('Ajuste avanzado no finito')
    if 'quarantine_enabled' in advanced and advanced['quarantine_enabled'] not in (True,False): raise ValueError('quarantine_enabled debe ser booleano')
    advanced={k:(bool(v) if k=='quarantine_enabled' else float(v)) for k,v in advanced.items()}
    if 'reciprocal_reject_pct' in advanced and 'repeat_reject_pct' not in advanced: advanced['repeat_reject_pct']=advanced['reciprocal_reject_pct']
    cfg=replace(cfg,**advanced).validate()
    labels={'reciprocal_warn_pct':'Reciprocidad aviso (%)','reciprocal_reject_pct':'Reciprocidad rechazo (%)','repeat_reject_pct':'Repetibilidad rechazo (%)','mad_threshold':'MAD local (z robusto)','min_good_fraction':'Fracción receptores válidos','geo_warn_pct':'Geometría aviso (%)','geo_reject_pct':'Geometría rechazo (%)','quarantine_enabled':'Cuarentena por MAD y recíproco crudo','quarantine_raw_rec_pct':'Reciprocidad cruda extrema (%)','quarantine_mad_extreme':'MAD extremo','quarantine_snr_max':'SNR maximo cuarentena'}
    for k,label in labels.items():
        if k in advanced: decisions=[d for d in decisions if d['PARAMETRO']!=label]; decisions.append(dict(PARAMETRO=label,VALOR=getattr(cfg,k),ORIGEN='MANUAL',CRITERIO='Ajuste avanzado de usuario'))
        elif k not in ('reciprocal_warn_pct','reciprocal_reject_pct'): decisions.append(dict(PARAMETRO=label,VALOR=getattr(cfg,k),ORIGEN='REGLA_INTERNA',CRITERIO='Criterio reproducible aplicado automáticamente; no estimación instrumental'))
    ids=np.arange(1,n+1); a,b=iv[:,1:3].astype(int).T; I=iv[:,3]; V=iv[:,4:]; structural=(ids!=a[:,None])&(ids!=b[:,None])&np.isfinite(V)&(abs(V)<8.6)&~np.isin(ids,excluded)
    local=(b>0)&np.isfinite(I)&(abs(I)>0)&(abs(I)<=3)&~np.isin(a,excluded)&~np.isin(b,excluded)
    valid=structural&local[:,None]; qvalid=valid&np.isfinite(q)&(q>=0)
    dvs=[]; rhos=[]; gs=[]; xx=xyz-xyz.min(0)
    for j in np.flatnonzero(local):
        rr=np.flatnonzero(qvalid[j]); u,v=np.triu_indices(len(rr),1); m,k=rr[u],rr[v]
        if not len(m): continue
        d=-(V[j,m]-V[j,k]); g,_=geometry(xx,a[j]-1,b[j]-1,m,k,None)
        with np.errstate(divide='ignore',invalid='ignore'): rho=d/I[j]/g
        dvs.append(abs(d)*1000); rhos.append(rho[np.isfinite(rho)]); gs.append(abs(g))
    def cat(z): return np.concatenate(z) if z else np.array([])
    metrics=pd.DataFrame([{'VARIABLE':name,**stats_vector(arr)} for name,arr in [('I absoluta local (mA), incluye cero',abs(I[b>0])*1000),('I positiva en magnitud evaluable (mA)',abs(I[local])*1000),('V individual (mV)',V[valid]*1000),('|V| individual (mV)',abs(V[valid])*1000),('Q original',q[qvalid]),('|ΔV| (mV)',cat(dvs)),('ρ aparente con signo (Ω·m)',cat(rhos)),('|G| (1/m)',cat(gs)),('Error recíproco/repetido piloto (%)',pilot.ERROR_PCT)]])
    return {'cfg':cfg,'electrode_evidence':ev,'decisions':pd.DataFrame(decisions),'threshold_tests':pd.DataFrame(tests,columns=['PARAMETRO','UMBRAL','N','INYECCIONES','MEDIANA_ERROR_PCT','P80_ERROR_PCT','ACEPTABLE']),'metrics':metrics,'pilot':pilot}


def symmetric_error(x,y):
    den=abs(x)+abs(y)
    return np.divide(200*abs(x-y),den,out=np.zeros_like(den,dtype=float),where=den>0)

def reciprocity_repeat(df,cfg,n_e):
    a,b,m,n=[df[k].to_numpy(np.int64)-1 for k in ('A_ID','B_ID','M_ID','N_ID')]
    sign=np.where(a<b,1.,-1.)*np.where(m<n,1.,-1.); ab=np.minimum(a,b)*n_e+np.maximum(a,b); mn=np.minimum(m,n)*n_e+np.maximum(m,n)
    base=n_e*n_e; key=ab*base+mn; reciprocal_key=mn*base+ab
    R=df.DOBS_V_PER_A.to_numpy()*sign; I=abs(df.CURRENT_A.to_numpy()); floor=cfg.reciprocal_abs_tolerance_v/I
    # Agrupar en forma canónica para soportar inversiones A/B y repeticiones reales.
    tmp=pd.DataFrame({'key':key,'R':R,'floor':floor})
    agg=tmp.groupby('key',sort=True).agg(Rmed=('R','median'),Rmin=('R','min'),Rmax=('R','max'),floor=('floor','max'),count=('R','size'))
    direct=agg.reindex(key); other=agg.reindex(reciprocal_key)
    has=other['count'].notna().to_numpy() & cfg.reciprocal_enabled
    rr=other.Rmed.to_numpy(); err=np.full(len(df),np.nan); diff=np.full(len(df),np.nan)
    err[has]=symmetric_error(R[has],rr[has]); diff[has]=abs(R[has]-rr[has])
    tol=floor+other.floor.to_numpy(); warn=has&(err>cfg.reciprocal_warn_pct)&(diff>tol); reject=has&(err>cfg.reciprocal_reject_pct)&(diff>tol)
    repeated=(direct['count'].to_numpy()>1)&cfg.repeat_enabled
    rlo=direct.Rmin.to_numpy(); rhi=direct.Rmax.to_numpy(); repeat_error=np.where(repeated,symmetric_error(rlo,rhi),np.nan)
    repeat_reject=repeated&(repeat_error>cfg.repeat_reject_pct)&(abs(rhi-rlo)>2*direct.floor.to_numpy())
    df['CANONICAL_KEY']=key; df['RECIPROCAL_KEY']=reciprocal_key; df['R_CANONICAL']=R
    df['REC_AVAILABLE']=has; df['REC_ERROR_PCT']=err; df['REC_DIFF_R']=diff; df['REC_WARN']=warn; df['REC_REJECT']=reject
    df['REPEAT_COUNT']=direct['count'].to_numpy(); df['REPEAT_ERROR_PCT']=repeat_error; df['REPEAT_REJECT']=repeat_reject
    return df

def set_physical_flags(df,cfg):
    g=df.GEOMETRIC_G_1_PER_M.to_numpy(); R=df.DOBS_V_PER_A.to_numpy(); rho=df.RHO_A_OHM_M_DIAG.to_numpy(); dv=abs(df.VMN_VOLTS.to_numpy()); ge=df.G_ERROR_PCT.to_numpy()
    df['INVALID_GEOMETRY']=~np.isfinite(g)|~np.isfinite(R)|~np.isfinite(rho)|(abs(g)<cfg.min_abs_g)
    df['K_REJECT']=False if cfg.max_abs_k_m is None else abs(df.GEOMETRIC_K_M)>cfg.max_abs_k_m
    df['LOW_DV']=dv<cfg.min_dv_v
    df['RHO_NONPOSITIVE']=rho<=0
    df['RHO_OUTSIDE_RANGE']=cfg.rho_range_enabled & (rho>0)&((rho<cfg.rho_min)|(rho>cfg.rho_max))
    df['G_CANCELLATION_WARN']=df.G_CANCELLATION_INDEX>100.; df['G_WARN']=(ge>cfg.geo_warn_pct)|df.G_CANCELLATION_WARN; df['G_REJECT']=(ge>cfg.geo_reject_pct)&(cfg.geo_policy=='reject')
    return df

PHYSICAL_FLAGS=['INVALID_GEOMETRY','K_REJECT','LOW_DV','REC_REJECT','REPEAT_REJECT','G_REJECT','RHO_NONPOSITIVE','RHO_OUTSIDE_RANGE']

def mad_local(df,xyz,spacing,cfg,progress=None):
    scores=np.full(len(df),np.nan); counts=np.zeros(len(df),dtype=np.int16)
    if cfg.mad_enabled:
        base=~df[PHYSICAL_FLAGS].any(axis=1); groups=df[base].groupby('ROW',sort=False).indices
        # groupby indices are relative to the filtered frame; map to absolute candidate rows.
        absidx=np.flatnonzero(base.to_numpy()); xy=xyz[:,:2]-xyz[:,:2].min(axis=0)
        for k,ii in enumerate(groups.values()):
            idx=absidx[ii]
            if len(idx)<=cfg.mad_min_neighbors: continue
            f=df.iloc[idx]; M=xy[f.M_ID.to_numpy()-1]; N=xy[f.N_ID.to_numpy()-1]; center=(M+N)/2
            az=np.arctan2(N[:,1]-M[:,1],N[:,0]-M[:,0]); L=f.MN_DISTANCE_M.to_numpy()
            features=np.column_stack((center/(2*spacing),np.log(L/spacing),np.cos(2*az),np.sin(2*az),np.log(abs(f.GEOMETRIC_G_1_PER_M.to_numpy())*spacing)))
            tree=cKDTree(features); d,near=tree.query(features,k=min(cfg.mad_k+1,len(idx)),distance_upper_bound=cfg.mad_radius)
            keep=(near<len(idx))&(near!=np.arange(len(idx))[:,None]); x=np.log10(f.RHO_A_OHM_M_DIAG.to_numpy())
            xx=np.where(keep,x[np.minimum(near,len(idx)-1)],np.nan)
            nn=keep.sum(1); ok=nn>=cfg.mad_min_neighbors; counts[idx]=nn
            if ok.any():
                med=np.nanmedian(xx[ok],axis=1); mad=np.nanmedian(abs(xx[ok]-med[:,None]),axis=1)
                scores[idx[ok]]=(x[ok]-med)/np.maximum(1.4826*mad,cfg.mad_scale_floor)
            if progress: progress('MAD local',k+1,len(groups))
    df['MAD_N']=counts; df['MAD_Z']=scores; df['MAD_WARN']=abs(scores)>cfg.mad_threshold
    corroborated=df.REC_WARN | (df.G_WARN & df.ELECTRODE_WARN)
    df['MAD_REJECT']=df.MAD_WARN & ((cfg.mad_policy=='reject')|((cfg.mad_policy=='corroborated')&corroborated))
    return df

def quarantine_raw_reciprocals(df,iv,q,channels,cfg):
    # MAD + recíproco crudo extremo y Q deficiente. No se usan residuos de inversión.
    df['QUARANTINE_RAW_REC']=False
    df['RAW_REC_COUNT']=0
    df['RAW_REC_MIN_ERROR_PCT']=np.nan
    df['RAW_REC_MAX_ERROR_PCT']=np.nan
    cols=['ROW','SERIAL_NO','A_ID','B_ID','M_ID','N_ID','MAD_Z','R_DIRECT','REC_SERIAL','REC_A','REC_B','R_REC_ALIGNED','Q_REC_A','Q_REC_B','RAW_REC_ERROR_PCT','RAW_REC_DIFF_R','ABS_TOL_R','Q_BAD','EXTREME','QUARANTINED']
    evidence=[]
    if not (cfg.quarantine_enabled and cfg.mad_enabled and cfg.reciprocal_enabled): return pd.DataFrame(columns=cols)
    n=q.shape[1]
    physical=(channels.STRUCTURAL_OK.to_numpy().reshape(-1,n)&~channels.POSSIBLE_SATURATION.to_numpy().reshape(-1,n)&~channels.LOW_CHANNEL_V.to_numpy().reshape(-1,n))
    I=iv[:,3]*cfg.current_scale
    source_rows={}
    for j,(_,a,b) in enumerate(iv[:,:3].astype(int)):
        if b<1 or not np.isfinite(I[j]) or abs(I[j])<cfg.current_min_a or (cfg.current_max_a is not None and abs(I[j])>cfg.current_max_a): continue
        source_rows.setdefault(tuple(sorted((a,b))),[]).append(j)
    eligible=df.MAD_WARN & ~df.REC_AVAILABLE & ~df[PHYSICAL_FLAGS+['MAD_REJECT']].any(axis=1)
    for idx,row in df.loc[eligible].iterrows():
        a,b,m,nr=map(int,(row.A_ID,row.B_ID,row.M_ID,row.N_ID)); u,v=a-1,b-1
        checks=[]
        for j in source_rows.get(tuple(sorted((m,nr))),[]):
            if not (physical[j,u] and physical[j,v]): continue
            qa,qb=q[j,u],q[j,v]
            if not (np.isfinite(qa) and np.isfinite(qb) and 0<=qa<=cfg.qc_q_max and 0<=qb<=cfg.qc_q_max): continue
            rec_serial,ra,rb=map(int,iv[j,:3]); sign=1. if (ra,rb)==(m,nr) else -1.
            rr=sign*cfg.polarity*cfg.voltage_scale*(iv[j,4+u]-iv[j,4+v])/I[j]
            direct=float(row.DOBS_V_PER_A); den=abs(direct)+abs(rr)
            if not np.isfinite(rr) or den<=0: continue
            error=200*abs(direct-rr)/den; diff=abs(direct-rr)
            tol=cfg.reciprocal_abs_tolerance_v*(1/abs(row.CURRENT_A)+1/abs(I[j]))
            bad=max(qa,qb)>cfg.pair_q_max
            extreme=error>cfg.quarantine_raw_rec_pct and diff>tol
            checks.append(dict(ROW=int(row.ROW),SERIAL_NO=int(row.SERIAL_NO),A_ID=a,B_ID=b,M_ID=m,N_ID=nr,MAD_Z=float(row.MAD_Z),R_DIRECT=direct,REC_SERIAL=rec_serial,REC_A=ra,REC_B=rb,R_REC_ALIGNED=float(rr),Q_REC_A=float(qa),Q_REC_B=float(qb),RAW_REC_ERROR_PCT=float(error),RAW_REC_DIFF_R=float(diff),ABS_TOL_R=float(tol),Q_BAD=bool(bad),EXTREME=bool(extreme)))
        if checks:
            # Una contraparte evaluable concordante o con Q bueno impide cuarentena.
            quarantine=all(c['Q_BAD'] and c['EXTREME'] for c in checks)
            df.loc[idx,'RAW_REC_COUNT']=len(checks)
            df.loc[idx,'RAW_REC_MIN_ERROR_PCT']=min(c['RAW_REC_ERROR_PCT'] for c in checks)
            df.loc[idx,'RAW_REC_MAX_ERROR_PCT']=max(c['RAW_REC_ERROR_PCT'] for c in checks)
            df.loc[idx,'QUARANTINE_RAW_REC']=quarantine
            evidence.extend(dict(c,QUARANTINED=quarantine) for c in checks)
    return pd.DataFrame(evidence,columns=cols)

def uncertainty(df,cfg):
    """Estimate an empirical resistance error scale; no imposed relative percentage."""
    from scipy.optimize import nnls
    valid=~df[['INVALID_GEOMETRY','LOW_DV','QUARANTINE_RAW_REC']+(['QUARANTINE_MAD_SNR'] if 'QUARANTINE_MAD_SNR' in df else [])].any(axis=1)
    v=df.loc[valid,['CANONICAL_KEY','RECIPROCAL_KEY','R_CANONICAL','SERIAL_NO']]
    groups=v.groupby('CANONICAL_KEY',sort=True).agg(r=('R_CANONICAL','median'),partner=('RECIPROCAL_KEY','first'),count=('R_CANONICAL','size'))
    # One comparison per reciprocal unordered quadrupole, not two directions.
    pairs=groups[(groups.index<groups.partner)&groups.partner.isin(groups.index)]
    partner=groups.reindex(pairs.partner.to_numpy())
    r1=pairs.r.to_numpy(); r2=partner.r.to_numpy()
    cal=pd.DataFrame({'MAG_R':(abs(r1)+abs(r2))/2,'DIFF_R':r1-r2,'TYPE':'RECIPROCAL'})
    # One disjoint pair per repeated canonical configuration (chronological order).
    reps=v[v.CANONICAL_KEY.isin(groups.index[groups['count']>=2])].sort_values('SERIAL_NO').groupby('CANONICAL_KEY').R_CANONICAL.agg(['first','last'])
    if len(reps):
        rep=pd.DataFrame({'MAG_R':(abs(reps['first'])+abs(reps['last']))/2,'DIFF_R':reps['first']-reps['last'],'TYPE':'REPEAT'})
        cal=pd.concat([cal,rep],ignore_index=True)
    cal=cal[np.isfinite(cal.MAG_R)&np.isfinite(cal.DIFF_R)&(cal.MAG_R>0)].copy()
    # Robust magnitude bins. Median |difference| / (0.67449 sqrt(2)) estimates
    # a per-observation Gaussian scale under equal independent zero-centered errors.
    # Shared channels make comparisons correlated: this is an effective error model.
    bins=[]; a=b=None; status='INSUFFICIENT_CALIBRATION'
    if len(cal)>=60 and cal.MAG_R.nunique()>=6:
        cal['BIN']=pd.qcut(cal.MAG_R,q=min(8,len(cal)//15),duplicates='drop')
        for _,f in cal.groupby('BIN',observed=True):
            if len(f)<10: continue
            bins.append({'MAG_R':float(f.MAG_R.median()),'SIGMA_R':float(np.median(abs(f.DIFF_R))/(0.67448975*np.sqrt(2))),'N':len(f)})
        if len(bins)>=3:
            t=pd.DataFrame(bins); x=t.MAG_R.to_numpy(); y=t.SIGMA_R.to_numpy(); xs=max(np.median(x),1e-12); ys=max(np.median(y),1e-12)
            # NNLS in variance space, balanced across magnitude bins.
            w=1/np.maximum((y/ys)**2,0.1)
            design=np.column_stack([np.ones(len(x)),(x/xs)**2]); coef=nnls(design*w[:,None],(y/ys)**2*w)[0]
            a=float(np.sqrt(coef[0])*ys); b=float(np.sqrt(coef[1])*ys/xs)
            if np.isfinite(a+b) and a+b>0: status='EMPIRICAL_EFFECTIVE'
    R=df.DOBS_V_PER_A.to_numpy(); g=df.GEOMETRIC_G_1_PER_M.to_numpy(); sg=df.SIGMA_G_1_PER_M.to_numpy()
    sigma=np.full(len(df),np.nan)
    if status=='EMPIRICAL_EFFECTIVE':
        sigma=np.hypot(a,b*abs(R)); sigma=np.where(sigma>0,sigma,np.nan)
    # Local disagreement is additional evidence, not an independently measured true error.
    rec=df.REC_DIFF_R.to_numpy()/np.sqrt(2)
    repeat=abs(R)*df.REPEAT_ERROR_PCT.to_numpy()/100/np.sqrt(2)
    sigma=np.fmax(sigma,np.fmax(rec,repeat)); sigma=np.where(sigma>0,sigma,np.nan)
    with np.errstate(divide='ignore',invalid='ignore'):
        relative=sigma/abs(R); srho_elec=sigma/abs(g)
        srho_total=np.hypot(srho_elec,abs(R)*sg/g**2)
    df['STD_R_V_PER_A']=sigma; df['STD_R_REL']=relative; df['STD_RHO_ELECTRICAL_OHM_M']=srho_elec; df['STD_RHO_OHM_M']=srho_total
    df['ERROR_ESTIMATION']=np.where(np.isfinite(sigma),status if status=='EMPIRICAL_EFFECTIVE' else 'LOCAL_DISAGREEMENT_ONLY','NOT_ESTIMATED')
    model={'status':status,'a_ohm':a,'b_relative':b,'reciprocal_pairs':int(len(pairs)),'repeat_pairs':int(len(reps)), 'calibration_count':int(len(cal)), 'bins':bins,'assumptions':'Effective empirical scale; shared channels and systematic errors are not resolved. No imposed 5% or noise floor.','geometry_uncertainty':'not estimated' if cfg.position_sigma_m is None else 'propagated supplied horizontal standard deviation'}
    return model

def forest(mi,ni,qmax,dist,xyz,spacing,seed,cost=None,strata=None):
    if not len(mi): return np.empty(0,int)
    used=np.unique(np.r_[mi,ni]); parent=np.arange(len(xyz)); rank=np.zeros(len(xyz),int)
    def find(u):
        while parent[u]!=u: parent[u]=parent[parent[u]]; u=parent[u]
        return u
    def union(u,v):
        u,v=find(u),find(v)
        if u==v: return False
        if rank[u]<rank[v]: u,v=v,u
        parent[v]=u
        if rank[u]==rank[v]: rank[u]+=1
        return True
    az=np.mod(np.arctan2((xyz[ni]-xyz[mi])[:,1],(xyz[ni]-xyz[mi])[:,0]),np.pi)
    group=6*np.digitize(dist/spacing,[1.5,3.,6.])+np.minimum((az*6/np.pi).astype(int),5)
    if strata is not None: group=group*3+np.asarray(strata,int)
    rng=np.random.default_rng(seed); queues={}
    for g in np.unique(group):
        idx=np.flatnonzero(group==g); tie=rng.random(len(idx))
        order=np.lexsort((tie,qmax[idx])) if cost is None else np.lexsort((tie,qmax[idx],cost[idx]))
        queues[g]=idx[order]
    keys=list(queues); rng.shuffle(keys); pointers={k:0 for k in keys}; chosen=[]
    while len(chosen)<len(used)-1:
        active=False
        for k in keys:
            q=queues[k]; i=pointers[k]
            if i>=len(q): continue
            active=True; pointers[k]+=1; j=q[i]
            if union(mi[j],ni[j]): chosen.append(j)
            if len(chosen)>=len(used)-1: break
        if not active: break
    return np.asarray(chosen,int)

BASE_KEYS=['SERIAL_NO','A_ID','B_ID','M_ID','N_ID']

def quarantine_mad_snr(df,cfg):
    # Preliminary empirical scale; no inverse residuals. Protect agreeing qualified reciprocals.
    with np.errstate(divide='ignore',invalid='ignore'):
        snr=np.abs(df.DOBS_V_PER_A.to_numpy())/df.STD_R_V_PER_A.to_numpy()
    df['SNR_QC_PRELIM']=snr
    df['STD_R_QC_PRELIM']=df.STD_R_V_PER_A
    eligible=~df[PHYSICAL_FLAGS+['MAD_REJECT','QUARANTINE_RAW_REC']].any(axis=1)
    rec_support=df.REC_AVAILABLE & ~df.REC_WARN
    df['QUARANTINE_MAD_SNR']=eligible & cfg.quarantine_enabled & cfg.mad_enabled & (df.MAD_Z.abs()>=cfg.quarantine_mad_extreme) & np.isfinite(snr) & (snr<=cfg.quarantine_snr_max) & ~rec_support
    return df

def select_pairs(df,xyz,spacing,cfg,job,reference=None):
    flags=PHYSICAL_FLAGS+['MAD_REJECT','QUARANTINE_RAW_REC','QUARANTINE_MAD_SNR']; accepted=~df[flags].any(axis=1).to_numpy()
    mode_ok=np.ones(len(df),bool)
    if cfg.mode=='CONSECUTIVOS': mode_ok=(df.N_ID-df.M_ID).eq(1).to_numpy()
    eligible=accepted&mode_ok; selected=np.zeros(len(df),bool)
    warnings_=df[['ELECTRODE_WARN','REC_WARN','G_WARN','MAD_WARN']].sum(axis=1).to_numpy()
    cost=10*warnings_+np.minimum(np.nan_to_num(df.STD_R_REL.to_numpy(),nan=1.,posinf=10.),10)+df.Q_PAIR_MAX.to_numpy()/max(cfg.pair_q_max,1)
    if reference is not None:
        if cfg.mode!='INDEPENDIENTES': raise ValueError('La referencia exige INDEPENDIENTES')
        selected=eligible & pd.MultiIndex.from_frame(df[BASE_KEYS]).isin(reference)
    elif cfg.mode!='INDEPENDIENTES': selected=eligible.copy()
    else:
        from adaptativo import choose_forest
        forest_audit=[]
        subset=df[eligible]; idx0=np.flatnonzero(eligible)
        for ii in subset.groupby('ROW',sort=False).indices.values():
            idx=idx0[ii]; f=df.iloc[idx]; s=int(f.SERIAL_NO.iloc[0])
            local,audit_rows=choose_forest(forest,f,xyz,spacing,20261201+s,cost[idx])
            selected[idx[local]]=True
            forest_audit.extend(dict(SERIAL_NO=s,A_ID=int(f.A_ID.iloc[0]),B_ID=int(f.B_ID.iloc[0]),**rr) for rr in audit_rows)
        df.attrs["forest_audit"]=forest_audit
    df['ELIGIBLE_MODE']=mode_ok; df['PHYSICAL_STAT_OK']=accepted; df['SELECTED']=selected
    df['STATUS']=np.select([~accepted,~mode_ok,~selected, warnings_>0],['REJECTED','OUTSIDE_MODE','NOT_SELECTED','ACCEPTED_WARNING'],default='ACCEPTED')
    # First failure in explicit sequence; all flags are available independently.
    df['FIRST_REASON']=np.select([df[f].to_numpy(bool) for f in flags]+[~mode_ok,~selected],flags+['OUTSIDE_MODE','REDUNDANCY'],default='ACCEPTED')
    return df

# Registro auditable de inyecciones, canales y cuadripolos potenciales.
def trace_instrumental(iv,q,inj,ch,elec,rec_ok,cfg):
    n=len(elec); ids=np.arange(1,n+1); s,a,b=iv[:,:3].astype(int).T
    manual=np.isin(ids,cfg.manual_excluded); disabled=np.isin(ids,cfg.disabled_excluded)
    src_manual=manual[a-1]|((b>0)&manual[np.maximum(b-1,0)])
    src_disabled=disabled[a-1]|((b>0)&disabled[np.maximum(b-1,0)])
    inj['FIRST_REASON']=np.select([b<0,src_manual,src_disabled,~inj.CURRENT_OK,~inj.QC_INITIAL,inj.PAIR_RECEIVERS<2],['B_NO_LOCAL','FUENTE_EXCLUIDA_MANUAL','FUENTE_DESACTIVADA','CORRIENTE_INVALIDA_O_FUERA_UMBRAL','QC_INYECCION_INSUFICIENTE','MENOS_DE_DOS_RECEPTORES'],default='ACEPTADA')
    # La razón de canal es independiente de la aceptación de la inyección.
    ch['FIRST_CHANNEL_REASON']=np.select([ch.SOURCE,np.tile(manual,len(iv)),np.tile(disabled,len(iv)),~ch.STRUCTURAL_OK,ch.POSSIBLE_SATURATION,ch.LOW_CHANNEL_V,~np.isfinite(ch.Q)|(ch.Q<0),ch.Q>cfg.pair_q_max,~ch.PAIR_CHANNEL_OK],['ELECTRODO_CORRIENTE','RECEPTOR_EXCLUIDO_MANUAL','RECEPTOR_DESACTIVADO','POTENCIAL_INVALIDO','SATURACION_POSIBLE','POTENCIAL_INDIVIDUAL_BAJO','Q_INVALIDO','Q_SUPERA_UMBRAL','CANAL_NO_VALIDO'],default='ACEPTADO')
    ch['FIRST_REASON']=np.where(ch.SOURCE,'ELECTRODO_CORRIENTE',np.where(np.repeat(inj.FIRST_REASON.to_numpy()!='ACEPTADA',n),np.repeat(inj.FIRST_REASON.to_numpy(),n),ch.FIRST_CHANNEL_REASON))
    ch['USED_AS_RECEIVER_ELIGIBLE']=ch.PAIR_CHANNEL_OK & np.repeat(inj.FIRST_REASON.to_numpy()=='ACEPTADA',n)
    # Universo: todas las parejas M<N distintas de A y B, solo AB local.
    # Primera causa exclusiva: primero inyección, luego canal de mayor prioridad.
    priority=['RECEPTOR_EXCLUIDO_MANUAL','RECEPTOR_DESACTIVADO','POTENCIAL_INVALIDO','SATURACION_POSIBLE','POTENCIAL_INDIVIDUAL_BAJO','Q_INVALIDO','Q_SUPERA_UMBRAL','CANAL_NO_VALIDO','ACEPTADO']
    rank={r:i for i,r in enumerate(priority)}; channel=ch.FIRST_CHANNEL_REASON.to_numpy().reshape(-1,n)
    counts=[]; totals=[]
    for j in np.flatnonzero(b>0):
        rec=ids[(ids!=a[j])&(ids!=b[j])]; u,v=np.triu_indices(len(rec),1); m,k=rec[u],rec[v]
        ir=inj.FIRST_REASON.iloc[j]
        if ir!='ACEPTADA': reasons=np.full(len(m),ir,object)
        else:
            codes=np.array([rank.get(x,len(priority)-1) for x in channel[j,rec-1]])
            reasons=np.array(priority,object)[np.minimum(codes[u],codes[v])]; reasons[reasons=='ACEPTADO']='CANDIDATO'
        for reason in np.unique(reasons):
            keep=reasons==reason; num=int(keep.sum()); totals.append((int(s[j]),reason,num))
            counts.extend([(int(s[j]),int(a[j]),'A',reason,num),(int(s[j]),int(b[j]),'B',reason,num)])
            for role,x in [('M',m),('N',k)]:
                ct=np.bincount(x[keep],minlength=n+1); counts.extend((int(s[j]),int(i),role,reason,int(ct[i])) for i in np.flatnonzero(ct))
    detail=pd.DataFrame(counts,columns=['SERIAL_NO','ELECTRODO','ROL','MOTIVO','N_ABMN']); totals=pd.DataFrame(totals,columns=['SERIAL_NO','MOTIVO','N_ABMN'])
    return detail,totals


def trace_final(df,elec,inj,ch,pre,pre_totals):
    # Conteos por participación: un ABMN aparece en cuatro electrodos, no sumar como datos únicos.
    parts=[]
    for role in 'ABMN':
        t=df.groupby(['SERIAL_NO',role+'_ID','FIRST_REASON'],sort=False).size().rename('N_ABMN').reset_index().rename(columns={role+'_ID':'ELECTRODO','FIRST_REASON':'MOTIVO'}); t['ROL']=role; parts.append(t)
    final=pd.concat(parts,ignore_index=True)[['SERIAL_NO','ELECTRODO','ROL','MOTIVO','N_ABMN']]
    prior=pre[pre.MOTIVO!='CANDIDATO']; detail=pd.concat([prior,final],ignore_index=True); detail['ETAPA']=np.where(detail.MOTIVO.isin(prior.MOTIVO.unique()),'INSTRUMENTAL','ABMN')
    # Todas las participaciones quedan contabilizadas una sola vez por rol.
    by=detail.groupby(['ELECTRODO','ROL','MOTIVO','ETAPA'],sort=True).N_ABMN.sum().reset_index()
    summary=elec.copy(); ids=summary.ELECTRODO
    for role in 'ABMN':
        z=by[by.ROL==role]; summary[role+'_ABMN_POTENCIALES']=ids.map(z.groupby('ELECTRODO').N_ABMN.sum()).fillna(0).astype(int)
        summary[role+'_ABMN_CONSERVADOS']=ids.map(z[z.MOTIVO=='ACCEPTED'].groupby('ELECTRODO').N_ABMN.sum()).fillna(0).astype(int)
    instr=by[by.ETAPA=='INSTRUMENTAL']; reject=by[(by.ETAPA=='ABMN')&~by.MOTIVO.isin(['ACCEPTED','REDUNDANCY','OUTSIDE_MODE'])]; noselect=by[by.MOTIVO.isin(['REDUNDANCY','OUTSIDE_MODE'])]
    for label,z in [('ABMN_DESCARTE_INSTRUMENTAL',instr),('ABMN_DESCARTE_FISICO_ESTADISTICO',reject),('ABMN_NO_SELECCIONADOS',noselect)]: summary[label]=ids.map(z.groupby('ELECTRODO').N_ABMN.sum()).fillna(0).astype(int)
    summary['ABMN_CONSERVADOS']=summary[[r+'_ABMN_CONSERVADOS' for r in 'ABMN']].sum(axis=1)
    summary['ABMN_POTENCIALES']=summary[[r+'_ABMN_POTENCIALES' for r in 'ABMN']].sum(axis=1)
    summary['CANALES_RECEPTOR_VALIDOS']=ids.map(ch.groupby('ELECTRODO').USED_AS_RECEIVER_ELIGIBLE.sum()).fillna(0).astype(int)
    for label,mask in [('RECEPTOR_REGISTRADO',~ch.SOURCE),('RECEPTOR_DESCARTADO',~ch.SOURCE&~ch.USED_AS_RECEIVER_ELIGIBLE)]: summary[label]=ids.map(ch[mask].groupby('ELECTRODO').size()).fillna(0).astype(int)
    assert (summary.ABMN_POTENCIALES==summary[['ABMN_DESCARTE_INSTRUMENTAL','ABMN_DESCARTE_FISICO_ESTADISTICO','ABMN_NO_SELECCIONADOS','ABMN_CONSERVADOS']].sum(axis=1)).all()
    assert int(pre_totals.loc[pre_totals.MOTIVO=='CANDIDATO','N_ABMN'].sum())==len(df), 'Balance pre-ABMN incompatible'
    assert summary.ABMN_CONSERVADOS.sum()==4*int(df.SELECTED.sum())
    return summary,by,detail


XYZ_COLUMNS=['DATA_ID','SERIAL_NO','A_ID','B_ID','M_ID','N_ID','AX','AY','AZ','BX','BY','BZ','MX','MY','MZ','NX','NY','NZ','CURRENT_A','V_M_RAW','V_N_RAW','VMN_VOLTS','DOBS_V_PER_A','GEOMETRIC_G_1_PER_M','GEOMETRIC_K_M','RHO_A_OHM_M_DIAG','Q_M','Q_N','Q_PAIR_MAX','MN_DISTANCE_M']

def make_export(df,xyz):
    out=df[df.SELECTED].sort_values(['SERIAL_NO','M_ID','N_ID'],kind='stable').copy(); out.insert(0,'DATA_ID',np.arange(1,len(out)+1))
    for role in 'ABMN':
        for k,axis in enumerate('XYZ'): out[role+axis]=xyz[out[role+'_ID'].to_numpy(int)-1,k]
    return out

def validar_rango_resistividad_aparente(out,cfg):
    rho=out.RHO_A_OHM_M_DIAG.to_numpy(float)
    invalid=~np.isfinite(rho)|(rho<=0)
    if cfg.rho_range_enabled:
        invalid|=(rho<cfg.rho_min)|(rho>cfg.rho_max)
    if invalid.any():
        raise ValueError(f'Exportación bloqueada: {invalid.sum()} resistividades aparentes inválidas o fuera del rango configurado')
    return True

def resumen_rango_resistividad_aparente(df,out,cfg):
    rows=[]
    for etapa,frame in [('Antes de filtros ABMN (modo elegido)',df[df.ELIGIBLE_MODE]),('Después: datos seleccionados',out)]:
        rho=frame.RHO_A_OHM_M_DIAG.to_numpy(float)
        positive=np.isfinite(rho)&(rho>0); v=rho[positive]
        rows.append({'ETAPA':etapa,'N_TOTAL':len(rho),'N_POSITIVOS_FINITOS':len(v),
                     'RHO_A_MIN_OHM_M':float(v.min()) if len(v) else np.nan,
                     'RHO_A_MAX_OHM_M':float(v.max()) if len(v) else np.nan,
                     'N_NO_POSITIVOS_O_NO_FINITOS':int((~positive).sum()),
                     'N_BAJO_RANGO':int((v<cfg.rho_min).sum()) if cfg.rho_range_enabled else 0,
                     'N_SOBRE_RANGO':int((v>cfg.rho_max).sum()) if cfg.rho_range_enabled else 0})
    return pd.DataFrame(rows)

def validar_xyz(out,xyz):
    if not len(out): raise ValueError('No hay datos seleccionados para inversión')
    if not np.isfinite(out[XYZ_COLUMNS].to_numpy(float)).all() or not out.DATA_ID.is_unique: raise ValueError('XYZ inválido')
    idx=out[[r+'_ID' for r in 'ABMN']].to_numpy(int)-1
    if not (np.all((idx>=0)&(idx<len(xyz))) and np.all(np.diff(np.sort(idx,axis=1),axis=1)>0)): raise ValueError('ABMN inválido')
    a,b,m,n=idx.T; g,_=geometry(xyz-xyz.min(0),a,b,m,n,None)
    if not np.allclose(g,out.GEOMETRIC_G_1_PER_M,rtol=1e-4,atol=1e-9): raise ValueError('G incompatible')
    if not np.allclose(out.VMN_VOLTS/out.CURRENT_A,out.DOBS_V_PER_A,rtol=1e-10,atol=1e-12): raise ValueError('V/I incompatible')
    if not np.allclose(out.DOBS_V_PER_A/g,out.RHO_A_OHM_M_DIAG,rtol=1e-4,atol=1e-5) or np.any(out.RHO_A_OHM_M_DIAG<=0): raise ValueError('ρa incompatible')
    for role in 'ABMN':
        if not np.allclose(out[[role+k for k in 'XYZ']],xyz[out[role+'_ID'].to_numpy(int)-1],rtol=0,atol=.01): raise ValueError('XYZ de electrodos incompatible')
    return True

def save_csv(df,path,**kw):
    if kw.get('compression')=='gzip': kw['compression']={'method':'gzip','compresslevel':3}
    df.to_csv(path,index=False,float_format='%.17g',**kw)

def procesar_job(entrada,user,output_dir,progress=None,on_stage=None,prepared=None,reference=None):
    start=time.perf_counter(); job=entrada.job
    iv,n,nominal,meta=leer_iv(entrada.iv); q,q_extra=leer_q(entrada.q,iv,n); xyz,ll,kml_labels=leer_kml(entrada.kml,n)
    notes=[]
    try: check=leer_elec(entrada.elec_check,n)
    except ValueError as e: notes.append(f'elec_check no utilizado: {e}'); check=leer_elec(None,n)
    try: log=leer_log(entrada.log,iv)
    except ValueError as e: notes.append(f'LOG no utilizado: {e}'); log=leer_log(None,iv)
    if entrada.elec_check is None: notes.append('Sin elec_check: diagnóstico por Q únicamente')
    if entrada.log is None: notes.append('Sin LOG: sin trazabilidad temporal')
    prior=prepared if prepared is not None else resolve_config(iv,q,check,xyz,user)
    cfg=prior['cfg']
    if prior['decisions'].ORIGEN.eq('RESPALDO_OPERATIVO').any(): notes.append('Algunos umbrales utilizan respaldo operativo; revisar UMBRALES_APLICADOS.csv.')
    if on_stage: on_stage('prior',prior)
    dist=np.linalg.norm(xyz[:,None]-xyz[None,:],axis=2); np.fill_diagonal(dist,np.inf); spacing=float(np.median(dist.min(1)))
    inj,channels,elec,rec_ok=instrumental(iv,q,q_extra,check,log,cfg)
    elec['X_EPSG9377']=xyz[:,0]; elec['Y_EPSG9377']=xyz[:,1]; elec['Z_ASUMIDA_M']=xyz[:,2]
    pre,pre_totals=trace_instrumental(iv,q,inj,channels,elec,rec_ok,cfg)
    if progress: progress('QC instrumental',1,1)
    if on_stage: on_stage('instrumental', {'job':job,'xyz':xyz,'inj':inj,'electrodes':elec})
    df=generar_candidatos(iv,q,xyz,inj,elec,rec_ok,cfg,progress)
    reciprocity_repeat(df,cfg,n); set_physical_flags(df,cfg)
    if on_stage: on_stage('physical', {'job':job,'candidates':df})
    if progress: progress('Reciprocidad y geometría',1,1)
    mad_local(df,xyz,spacing,cfg,progress)
    raw_reciprocal_evidence=quarantine_raw_reciprocals(df,iv,q,channels,cfg)
    cfg=replace(cfg,save_full_candidates=False)
    preliminary_error=uncertainty(df,cfg)
    quarantine_mad_snr(df,cfg)
    error_model=uncertainty(df,cfg)
    if "holdout" in prior:
        from adaptativo import calibrate
        calibrated,cal_diag=calibrate(df,cfg,prior["holdout"])
        if calibrated is not None: error_model=calibrated
        else: notes.append("V5: calibración reservada insuficiente; se conserva escala previa, revisar.")
        prior["calibration_audit"]=cal_diag
    select_pairs(df,xyz,spacing,cfg,job,reference=reference)
    notes.append('V5: selección independiente a partir de candidatos admisibles; MAD extremo + SNR preliminar bajo sin recíproco concordante.')
    if error_model['status'] not in ('EMPIRICAL_EFFECTIVE','EMPIRICAL_V5_EFFECTIVE'): notes.append('Calibración de incertidumbre insuficiente; valores no estimados quedan vacíos.')
    elif error_model['status']=='EMPIRICAL_V5_EFFECTIVE': notes.append('Escala V5 efectiva: revisar soporte reservado y AUDITORIA_V5.json; no equivale a calibración instrumental absoluta.')
    if cfg.position_sigma_m is None: notes.append('Sin precisión posicional medida: incertidumbre geométrica no estimada; índice de cancelación solo diagnóstico.')
    elec,by_elec,detail_elec=trace_final(df,elec,inj,channels,pre,pre_totals)
    out=make_export(df,xyz)
    validar_rango_resistividad_aparente(out,cfg)
    rho_summary=resumen_rango_resistividad_aparente(df,out,cfg)
    # Balance secuencial en universo ABMN generado; recíprocos se buscan antes de limitar modo.
    remaining=np.ones(len(df),bool); balance=[{'ETAPA':'Candidatos tras QC instrumental','DESCARTADOS':0,'RESTANTES':len(df)}]
    for flag in PHYSICAL_FLAGS+['MAD_REJECT','QUARANTINE_RAW_REC','QUARANTINE_MAD_SNR']:
        bad=remaining&df[flag].to_numpy(bool); remaining&=~bad; balance.append({'ETAPA':flag,'DESCARTADOS':int(bad.sum()),'RESTANTES':int(remaining.sum())})
    for label,mask in [('Fuera del modo',df.ELIGIBLE_MODE.to_numpy()),('Selección de base',df.SELECTED.to_numpy())]:
        removed=remaining&~mask; remaining&=mask; balance.append({'ETAPA':label,'DESCARTADOS':int(removed.sum()),'RESTANTES':int(remaining.sum())})
    assert np.array_equal(remaining,df.SELECTED.to_numpy())
    balance=pd.DataFrame(balance); folder=Path(output_dir)/f'Job-{job}'; folder.mkdir(parents=True,exist_ok=True)
    # No sobrescribir silenciosamente un resultado de una configuración diferente.
    if (folder/'CONFIGURACION.json').exists(): raise FileExistsError(f'{folder} ya procesado; elegir nueva carpeta de ejecución')
    save_csv(pd.DataFrame(df.attrs.get('forest_audit',[])),folder/'SELECCION_BOSQUES_V5.csv')
    save_csv(raw_reciprocal_evidence,folder/'RECIPROCIDAD_CRUDA_V45.csv')
    save_csv(df[df.QUARANTINE_RAW_REC],folder/'CUARENTENA_V45.csv')
    save_csv(df[df.QUARANTINE_MAD_SNR],folder/'CUARENTENA_MAD_SNR.csv')
    (folder/'MODELO_ERROR_PRELIMINAR.json').write_text(json.dumps(preliminary_error,indent=2))
    if reference is not None:
        mask=pd.MultiIndex.from_frame(df[BASE_KEYS]).isin(reference)
        save_csv(df.loc[mask & ~df.SELECTED,BASE_KEYS+['RHO_A_OHM_M_DIAG','MAD_Z','SNR_QC_PRELIM','STD_R_QC_PRELIM','FIRST_REASON']],folder/'REFERENCIA_NO_CONSERVADA.csv')
    save_csv(rho_summary,folder/'RANGO_RESISTIVIDAD_APARENTE.csv')
    save_csv(inj,folder/'INYECCIONES_QC.csv'); save_csv(channels,folder/'CANALES_QC.csv'); save_csv(elec,folder/'ELECTRODOS_QC.csv'); save_csv(balance,folder/'BALANCE_QC.csv')
    if len(check): save_csv(check,folder/'CHEQUEOS_ELECTRODOS.csv')
    if cfg.save_full_candidates: save_csv(df,folder/'ABMN_AUDITORIA.csv.gz',compression='gzip')
    save_csv(prior['metrics'],folder/'DIAGNOSTICO_INICIAL.csv'); save_csv(prior['decisions'],folder/'UMBRALES_APLICADOS.csv'); save_csv(prior['threshold_tests'],folder/'EVALUACION_UMBRALES.csv'); save_csv(prior['pilot'],folder/'COMPARACIONES_PILOTO.csv.gz',compression='gzip')
    save_csv(pre_totals,folder/'BALANCE_PRE_ABMN.csv'); save_csv(by_elec,folder/'ELECTRODOS_MOTIVOS.csv'); save_csv(detail_elec,folder/'ELECTRODOS_TRAZA_SERIAL.csv.gz',compression='gzip')
    # Registro de rechazo explícito, distinto de redundancia/selección.
    if cfg.save_full_candidates: save_csv(df[df.STATUS=='REJECTED'],folder/'ABMN_RECHAZADOS.csv.gz',compression='gzip')
    save_csv(df[df.REC_AVAILABLE][['SERIAL_NO','A_ID','B_ID','M_ID','N_ID','REC_ERROR_PCT','REC_DIFF_R','REC_WARN','REC_REJECT']],folder/'RECIPROCIDAD.csv.gz',compression='gzip')
    summary={'job':job,'electrodes':n,'records':len(iv),'local_AB':int((iv[:,2]!=-1).sum()),'QC_initial':int(inj.QC_INITIAL.sum()),'eligible_injections':int(inj.INJECTION_OK.sum()),'candidates':len(df),'rejected':int(df.STATUS.eq('REJECTED').sum()),'outside_mode':int(df.STATUS.eq('OUTSIDE_MODE').sum()),'not_selected':int(df.STATUS.eq('NOT_SELECTED').sum()),'selected':len(out),'selected_warn':int(df.STATUS.eq('ACCEPTED_WARNING').sum()),'reciprocal_evaluated':int(df.REC_AVAILABLE.sum()),'reciprocal_rejected':int(df.REC_REJECT.sum()),'MAD_evaluated':int(df.MAD_Z.notna().sum()),'MAD_flagged':int(df.MAD_WARN.sum()),'spacing_m':spacing,'sources_final':int(out[['A_ID','B_ID']].drop_duplicates().shape[0]),'disabled_ids':[int(i) for i in cfg.disabled_excluded],'pre_ABMN_total':int(pre_totals.N_ABMN.sum()),'pre_ABMN_rejected':int(pre_totals.loc[pre_totals.MOTIVO!='CANDIDATO','N_ABMN'].sum()),'elapsed_s':round(time.perf_counter()-start,2),'notes':notes}
    summary['quarantine_raw_rec']=int(df.QUARANTINE_RAW_REC.sum())
    summary['quarantine_mad_snr']=int(df.QUARANTINE_MAD_SNR.sum())
    summary['reference_n']=len(reference) if reference is not None else None
    summary['selection_policy']='reference_subset_no_refill' if reference is not None else 'independent_forest'
    assert summary['candidates']==sum(summary[k] for k in ('rejected','outside_mode','not_selected','selected'))
    metadata={'summary':summary,'header':meta,'crs':'EPSG:9377','z_policy':'flat_0','polarity_status':'convención instrumental -1; no validada independientemente','error_model':error_model,'user_config':asdict(user),'inputs':{k:{'name':Path(v).name,'sha256':hashlib.sha256(Path(v).read_bytes()).hexdigest()} for k,v in asdict(entrada).items() if k!='job' and v is not None}}
    (folder/'CONFIGURACION.json').write_text(json.dumps(asdict(cfg),indent=2,ensure_ascii=False))
    (folder/'METADATOS.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False))
    (folder/'MODELO_ERROR.json').write_text(json.dumps(error_model,indent=2,ensure_ascii=False))
    if len(out):
        validar_xyz(out,xyz)
        e=pd.DataFrame({'JOB':job,'ELECTRODO':np.arange(1,n+1),'X_EPSG9377':xyz[:,0],'Y_EPSG9377':xyz[:,1],'Z_ASUMIDA_M':xyz[:,2],'ETIQUETA_NORMALIZADA':[f'E{i}' for i in range(1,n+1)],'ETIQUETA_KML_FUENTE':kml_labels,'ORDEN_KML_INVERTIDO':False})
        suffix=f'Q{cfg.pair_q_max:g}_RHO_{cfg.rho_min:g}_{cfg.rho_max:g}' if cfg.rho_range_enabled else f'Q{cfg.pair_q_max:g}_RHO_SIN_RANGO'
        xp=folder/f'Job-{job}_ABMN_{suffix}.xyz'; ep=folder/f'Job-{job}_ELECTRODOS_EPSG9377.csv'
        save_csv(out[XYZ_COLUMNS],xp,sep=' '); save_csv(e,ep)
        save_csv(out[['DATA_ID','SERIAL_NO','A_ID','B_ID','M_ID','N_ID','STD_R_V_PER_A','STD_R_REL','STD_RHO_ELECTRICAL_OHM_M','STD_RHO_OHM_M','ERROR_ESTIMATION','REC_ERROR_PCT','G_ERROR_PCT','MAD_Z','RAW_REC_COUNT','RAW_REC_MIN_ERROR_PCT','RAW_REC_MAX_ERROR_PCT','STATUS']],folder/'INCERTIDUMBRE.csv')
        xyz_saved=pd.read_csv(xp,sep=r'\s+',float_precision='round_trip')
        validar_xyz(xyz_saved,pd.read_csv(ep)[['X_EPSG9377','Y_EPSG9377','Z_ASUMIDA_M']].to_numpy())
        validar_rango_resistividad_aparente(xyz_saved,cfg)
    else:
        notes.append('No quedaron observaciones; no se generó XYZ de inversión')
        (folder/'METADATOS.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False))
    if progress: progress('Exportación',1,1)
    return {'job':job,'folder':folder,'summary':summary,'iv':iv,'q':q,'xyz':xyz,'check':check,'inj':inj,'channels':channels,'electrodes':elec,'candidates':df,'selected':out,'balance':balance,'cfg':cfg,'error_model':error_model,'prior':prior,'electrode_reasons':by_elec,'rho_summary':rho_summary}

def write_manifest(folder,job,excluded):
    folder=Path(folder); xp,=folder.glob(f'Job-{job}_ABMN_*.xyz')
    paths=(xp,folder/f'Job-{job}_ELECTRODOS_EPSG9377.csv',folder/'INCERTIDUMBRE.csv')
    tab=pd.read_csv(xp,sep=r'\s+'); meta=json.loads((folder/'METADATOS.json').read_text()); cfg=json.loads((folder/'CONFIGURACION.json').read_text())
    manifest=dict(processing_version='V5.0',job=job,xyz=xp.name,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},n=len(tab),sources=int(tab.groupby(['A_ID','B_ID']).ngroups),excluded_new=list(excluded),disabled=meta['summary']['disabled_ids'],q_max=cfg['pair_q_max'],current_min_a=cfg['current_min_a'])
    manifest.update(processing_revision='V5.0-adaptativo',selection_policy='independent_forest_adaptive',rho_range_enabled=cfg['rho_range_enabled'], rho_min=cfg['rho_min'], rho_max=cfg['rho_max'], voltage_min_v=cfg['min_dv_v'])
    (folder/'MANIFEST_DATOS.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest

