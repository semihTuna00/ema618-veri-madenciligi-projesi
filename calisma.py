"""Tek sabit EMA6/18 V2 işlem veri setinde veri madenciliği dersi uygulaması.
Çalıştırma: python calisma.py. Canlı hesap/broker bağlantısı yoktur.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,sys,platform
import numpy as np
import pandas as pd
import sklearn,scipy
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier,export_text,plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,silhouette_score
from sklearn.inspection import permutation_importance
from sklearn.base import clone
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'sonuclar';OUT.mkdir(exist_ok=True)
FIG=ROOT/'grafikler';FIG.mkdir(exist_ok=True)
SEED=618;CUT=1796072400000;TZ=timezone(timedelta(hours=3))
SYMBOLS=['NAS100','US500','US2000','EURUSD','XAUUSD','SpotBrent']
NUM=['hour','weekday','side','ema_gap_atr','atr_pct','body_atr','range_atr','close_location','ret3_atr','ema6_slope_atr','h1_ema_gap_atr']
LABELS={'hour':'Giriş saati (TSİ)','weekday':'Haftanın günü','side':'İşlem yönü','ema_gap_atr':'M5 EMA farkı / ATR','atr_pct':'M5 ATR / fiyat (%)','body_atr':'Mum gövdesi / ATR','range_atr':'Mum aralığı / ATR','close_location':'Mum içi kapanış konumu','ret3_atr':'3 mum değişimi / ATR','ema6_slope_atr':'EMA6 eğimi / ATR','h1_ema_gap_atr':'H1 EMA farkı / ATR','symbol':'Ürün'}

def frame(symbol,tf):
 d=pd.DataFrame(json.loads((ROOT/'veri'/f'{symbol}-{tf}.json').read_text()),columns=['time','open','high','low','close'])
 assert d.time.is_monotonic_increasing and not d.time.duplicated().any()
 assert ((d.high>=d[['open','close']].max(axis=1))&(d.low<=d[['open','close']].min(axis=1))).all()
 d['ema6']=d.close.ewm(span=6,adjust=False).mean();d['ema18']=d.close.ewm(span=18,adjust=False).mean()
 previous=d.close.shift(1);tr=pd.concat([d.high-d.low,(d.high-previous).abs(),(d.low-previous).abs()],axis=1).max(axis=1)
 atr=np.full(len(d),np.nan)
 if len(d)>=14:
  atr[13]=tr.iloc[:14].mean()
  for i in range(14,len(d)):atr[i]=atr[i-1]+(tr.iloc[i]-atr[i-1])/14
 d['atr']=atr;d['close_at']=d.time+(300000 if tf=='m5' else 3600000)
 return d

raw=json.loads((ROOT/'veri/islem_defteri.json').read_text());frames={s:(frame(s,'m5'),frame(s,'h1')) for s in SYMBOLS};rows=[]
for t in raw['ledger']:
 m5,h1=frames[t['symbol']];i=int(np.searchsorted(m5.close_at.to_numpy(),t['entryTime'],side='left')-1)
 if i<3:raise ValueError('M5 geçmişi yetersiz')
 b=m5.iloc[i];bucket=(int(b.time)//3600000)*3600000
 # Same closed-H1 convention as the strategy: preceding H1 by M5 open bucket.
 j=int(np.searchsorted(h1.time.to_numpy(),bucket,side='left')-1)
 if j<14:raise ValueError('H1 geçmişi yetersiz')
 h=h1.iloc[j];atr=b.atr
 assert int(b.close_at)<t['entryTime'] and int(h.close_at)<=t['entryTime']
 local=datetime.fromtimestamp(t['entryTime']/1000,TZ)
 rows.append({'symbol':t['symbol'],'hour':local.hour+local.minute/60,'weekday':local.weekday(),'side':t['side'],
 'ema_gap_atr':(b.ema6-b.ema18)/atr,'atr_pct':100*atr/b.close,'body_atr':(b.close-b.open)/atr,
 'range_atr':(b.high-b.low)/atr,'close_location':(b.close-b.low)/(b.high-b.low) if b.high>b.low else .5,
 'ret3_atr':(b.close-m5.iloc[i-3].close)/atr,'ema6_slope_atr':(b.ema6-m5.iloc[i-1].ema6)/atr,
 'h1_ema_gap_atr':(h.ema6-h.ema18)/h.atr,'entry_at':t['entryTime'],'exit_at':t['exitTime'],
 'feature_m5_close_at':int(b.close_at),'feature_h1_close_at':int(h.close_at),'entry_tsi':local.isoformat(),
 'pnl':t['pnl'],'exit_reason':t['reason'],'target':int(t['pnl']>0)})
df=pd.DataFrame(rows).sort_values(['entry_at','symbol']).reset_index(drop=True)
duplicates=int(df.duplicated(['symbol','entry_at']).sum());assert duplicates==0
df[NUM]=df[NUM].replace([np.inf,-np.inf],np.nan)
assert len(df)==raw['trades']==200
train=(df.entry_at<CUT)&(df.exit_at<=CUT);test=df.entry_at>=CUT;purged=(~train)&(~test)
assert not purged.any(),'Sınırı aşan etiketler ayrıca çıkarılmalı'
X=df[NUM+['symbol']];y=df.target;Xtr=X[train];Xte=X[test];ytr=y[train];yte=y[test]
assert set([0,1])==set(ytr) and set([0,1])==set(yte)
def prep():return ColumnTransformer([('num',SimpleImputer(strategy='median'),NUM),('symbol',OneHotEncoder(handle_unknown='ignore'),['symbol'])])
models={
 'Çoğunluk temel modeli':Pipeline([('prep',prep()),('model',DummyClassifier(strategy='most_frequent'))]),
 'Karar Ağacı':Pipeline([('prep',prep()),('model',DecisionTreeClassifier(max_depth=3,min_samples_leaf=8,class_weight='balanced',random_state=SEED))]),
 'Random Forest':Pipeline([('prep',prep()),('model',RandomForestClassifier(n_estimators=300,max_depth=4,min_samples_leaf=8,max_features='sqrt',class_weight='balanced',random_state=SEED,n_jobs=1))])}
def scores(y,p,prob):return {'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'precision':precision_score(y,p,zero_division=0),'recall':recall_score(y,p,zero_division=0),'f1':f1_score(y,p,zero_division=0),'roc_auc':roc_auc_score(y,prob),'confusion_matrix':confusion_matrix(y,p,labels=[0,1]).tolist()}
result={};pred=df.loc[test,['symbol','entry_tsi','pnl','target','exit_reason']].copy()
for name,model in models.items():
 model.fit(Xtr,ytr);p=model.predict(Xte);prob=model.predict_proba(Xte)[:,1]
 result[name]={'train':scores(ytr,model.predict(Xtr),model.predict_proba(Xtr)[:,1]),'test':scores(yte,p,prob)}
 pred[name+' tahmin']=p;pred[name+' skor']=prob

# Descriptive associations and model interpretation; test data never chooses features or settings.
corr=df.loc[train,NUM+['target']].corr(method='pearson');corr.to_csv(OUT/'egitim-korelasyon.csv',encoding='utf-8-sig')
imp=permutation_importance(models['Random Forest'],Xte,yte,scoring='roc_auc',n_repeats=30,random_state=SEED,n_jobs=1)
importance=pd.DataFrame({'variable':X.columns,'label':[LABELS[k] for k in X.columns],'auc_drop_mean':imp.importances_mean,'auc_drop_std':imp.importances_std}).sort_values('auc_drop_mean',ascending=False)
importance.to_csv(OUT/'degisken-onemi-test.csv',index=False,encoding='utf-8-sig')
tree=model_tree=models['Karar Ağacı'];features=tree.named_steps['prep'].get_feature_names_out().tolist()
tree_rules=export_text(tree.named_steps['model'],feature_names=features,decimals=3)
(OUT/'karar-agaci-kurallari.txt').write_text(tree_rules,encoding='utf-8')

# Unsupervised comparison uses entry-time numeric features only; fitting/scaling on training only.
CLUSTER=['ema_gap_atr','atr_pct','body_atr','range_atr','close_location','ret3_atr','ema6_slope_atr','h1_ema_gap_atr']
cluster=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('kmeans',KMeans(n_clusters=3,n_init=20,random_state=SEED))])
cluster.fit(df.loc[train,CLUSTER]);df['cluster']=cluster.predict(df[CLUSTER]);ctr=cluster[:-1].transform(df.loc[train,CLUSTER]);sil=silhouette_score(ctr,df.loc[train,'cluster'])
clusters=[]
for k in range(3):
 a=df[train&(df.cluster==k)];b=df[test&(df.cluster==k)]
 clusters.append({'cluster':k,'train_n':len(a),'train_wr':float(a.target.mean()),'train_pnl':float(a.pnl.sum()),'test_n':len(b),'test_wr':float(b.target.mean()) if len(b) else None,'test_pnl':float(b.pnl.sum()),'train_features':a[CLUSTER].mean().to_dict()})

filters=[]
for name in ['Çoğunluk temel modeli','Karar Ağacı','Random Forest']:
 keep=pred[name+' tahmin'].to_numpy()==1;s=pred.loc[keep];filters.append({'name':name,'selected_n':len(s),'selected_net_pnl_fixed_lots':float(s.pnl.sum()),'selected_wr':float(s.target.mean()) if len(s) else None})
filters.insert(0,{'name':'Filtresiz mevcut test kayıtları','selected_n':int(test.sum()),'selected_net_pnl_fixed_lots':float(df.loc[test,'pnl'].sum()),'selected_wr':float(df.loc[test,'target'].mean())})
goodclusters=[r['cluster'] for r in clusters if r['train_n']>=10 and r['train_pnl']>0];s=df[test&df.cluster.isin(goodclusters)]
filters.append({'name':'Eğitim PnL pozitif K-Means kümeleri','selected_n':len(s),'selected_net_pnl_fixed_lots':float(s.pnl.sum()),'selected_wr':float(s.target.mean()) if len(s) else None,'clusters':goodclusters})

df.to_csv(OUT/'islem-ozellik-veriseti.csv',index=False,encoding='utf-8-sig');pred.to_csv(OUT/'test-tahminleri.csv',index=False,encoding='utf-8-sig')
data={'source':'Tek sabit full-r050-rr1.5-sl2 V2 yerel simülasyon defteri; gerçek broker işlemi değil','n':len(df),'train_n':int(train.sum()),'test_n':int(test.sum()),'purged_n':int(purged.sum()),'duplicates':duplicates,'missing_cells_numeric':int(df[NUM].isna().sum().sum()),'train_positive':int(ytr.sum()),'test_positive':int(yte.sum()),'total_positive':int(y.sum()),'total_nonpositive':int((y==0).sum()),'exit_reasons':df.exit_reason.value_counts().to_dict(),'period_start_tsi':datetime.fromtimestamp(1795395600000/1000,TZ).isoformat(),'period_end_tsi':datetime.fromtimestamp(1796374367700/1000,TZ).isoformat(),'split_tsi':'2026-12-01T00:00:00+03:00','numeric_features':NUM,'categorical_features':['symbol'],'target_definition':'1 if original net pnl>0; else0 (negative or zero). Not the same as TP/SL reason.','models':result,'feature_importance':importance.to_dict(orient='records'),'clusters':clusters,'silhouette_train':float(sil),'filters':filters,'hyperparameter_search':False,'seed':SEED,'rf_params':{'n_estimators':300,'max_depth':4,'min_samples_leaf':8,'max_features':'sqrt','class_weight':'balanced'},'tree_params':{'max_depth':3,'min_samples_leaf':8,'class_weight':'balanced'},'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'scipy':scipy.__version__},'data_leakage_checks':{'m5_closes_strictly_before_entry':bool((df.feature_m5_close_at<df.entry_at).all()),'h1_closed_at_or_before_entry':bool((df.feature_h1_close_at<=df.entry_at).all()),'train_labels_known_at_cut':bool((df.loc[train,'exit_at']<=CUT).all()),'excluded_predictors':['pnl','exitPrice','exit_at','exit_reason','balanceAfter','MFE/MAE','target','entry_at absolute timestamp'],'split_random_shuffle':False},'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'veri').glob('*.json')}}
(OUT/'sonuclar.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
def save(name,fig):fig.tight_layout();fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3));counts=df.groupby('symbol').target.agg(['count','sum']);ax.bar(counts.index,counts['count']-counts['sum'],label='Kazançsız',color='#bd6565');ax.bar(counts.index,counts['sum'],bottom=counts['count']-counts['sum'],label='Kazançlı',color='#17857c');ax.set(ylabel='İşlem sayısı',title='Tek sabit strateji veri seti: ürün ve sonuç dağılımı');ax.legend();save('siniflar',fig)
fig,ax=plt.subplots(figsize=(8,5));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r');names=[LABELS.get(c,'Sonuç sınıfı') for c in corr.columns];ax.set_xticks(range(len(names)),names,rotation=65,ha='right',fontsize=7);ax.set_yticks(range(len(names)),names,fontsize=7);fig.colorbar(im,ax=ax,label='Pearson r');ax.set_title('Yalnız eğitim kayıtlarında korelasyon');save('korelasyon',fig)
fig,axes=plt.subplots(1,3,figsize=(8.5,2.7))
for ax,name in zip(axes,models):
 cm=np.array(result[name]['test']['confusion_matrix']);ax.imshow(cm,cmap='Blues');ax.set_xticks([0,1],['Kazançsız','Kazançlı'],fontsize=8);ax.set_yticks([0,1],['Kazançsız','Kazançlı'],fontsize=8);ax.set_title(name,fontsize=9);ax.set_xlabel('Tahmin');ax.set_ylabel('Gerçek')
 for i in range(2):
  for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#162534',fontsize=12)
save('matrisler',fig)
fig,ax=plt.subplots(figsize=(8,3.2));v=importance.iloc[:8].iloc[::-1];ax.barh(v.label,v.auc_drop_mean,color='#187a7b');ax.axvline(0,color='gray',lw=.8);ax.set(xlabel='Değişken karıştırılınca test AUC düşüşü',title='Random Forest: testte permütasyon önemi');save('onem',fig)
fig,ax=plt.subplots(figsize=(9,4.3));plot_tree(tree.named_steps['model'],feature_names=features,class_names=['Kazançsız','Kazançlı'],filled=True,rounded=True,precision=2,ax=ax,fontsize=6);ax.set_title('Karar Ağacı - yalnız eğitim verisiyle öğrenilen kurallar');save('agac',fig)
fig,ax=plt.subplots(figsize=(8,3));x=np.arange(3);ax.bar(x-.17,[r['train_wr']*100 for r in clusters],width=.34,label='Eğitim',color='#257b80');ax.bar(x+.17,[(r['test_wr'] or 0)*100 for r in clusters],width=.34,label='Test',color='#c78036');ax.set_xticks(x,[f'Küme{k}' for k in range(3)]);ax.set(ylabel='Kazançlı işlem oranı (%)',title='K-Means: giriş özelliklerine göre3küme');ax.legend();save('kumeler',fig)
print(json.dumps({'n':len(df),'train':len(ytr),'test':len(yte),'models':{k:v['test'] for k,v in result.items()},'filters':filters,'silhouette':sil},ensure_ascii=False))

