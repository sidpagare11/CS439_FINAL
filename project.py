from pathlib import Path
from urllib.request import urlretrieve
import argparse
import os
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, ConfusionMatrixDisplay
import joblib

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='data')
parser.add_argument('--output', default='results')
parser.add_argument('--download', action='store_true')
parser.add_argument('--cleaned', default=None)
parser.add_argument('--synthetic', action='store_true')
args = parser.parse_args()
data = Path(args.data)
out = Path(args.output)
data.mkdir(exist_ok=True, parents=True)
out.mkdir(exist_ok=True, parents=True)
columns = 'FlightDate Reporting_Airline Tail_Number Origin Dest CRSDepTime CRSArrTime ArrTime ArrDelay ArrDel15 Cancelled Diverted Distance CRSElapsedTime'.split()
if args.synthetic:
    data = data / 'synthetic'
    data.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    for month in range(1, 7):
        rows = []
        for i in range(1200):
            date = f'2024-{month:02d}-{i % 28 + 1:02d}'
            origin = rng.choice(['EWR','JFK','LGA','ATL','ORD'])
            airline = rng.choice(['AA','DL','UA'])
            tail = f'N{i:05d}'
            delay = int(rng.normal(10, 25))
            actual = 540 + delay
            rows.append([date,airline,tail,'BOS',origin,700,900,actual//60*100+actual%60,delay,int(delay>=15),0,0,500,120])
            late = int(rng.random() < (0.65 if delay >= 15 else 0.12))
            d = 30 if late else 0
            hour = int(rng.choice([11,12,13,14,15]))
            rows.append([date,airline,tail,origin,'BOS',hour*100,(hour+2)*100,(hour+2)*100+d,d,late,0,0,500,120])
        pd.DataFrame(rows,columns=columns).to_csv(data / f'On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_{month}.zip',index=False,compression='zip')
    (out / 'SYNTHETIC_ONLY.txt').write_text('Artificial test data. Not BTS observations or research findings.')
if args.cleaned:
    sample = pd.read_csv(args.cleaned)
else:
    frames = []
    logs = []
    for month in range(1, 7):
        name = f'On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_{month}.zip'
        path = data / name
        if not path.exists() and args.download:
            urlretrieve('https://transtats.bts.gov/PREZIP/' + name, path)
        if not path.exists():
            path = next(data.glob(name[:-4] + " (*).zip"), path)
        with ZipFile(path) as archive:
            with archive.open(next(n for n in archive.namelist() if n.lower().endswith(".csv"))) as file:
                df = pd.read_csv(file, usecols=columns, low_memory=False)
        logs.append({'month': month, 'rows': len(df), 'duplicates': int(df.duplicated().sum()), **{f'missing_{c}': int(df[c].isna().sum()) for c in columns}})
        df = df.drop_duplicates()
        df['FlightDate'] = pd.to_datetime(df['FlightDate'])
        df = df[df.FlightDate.between('2024-01-01', '2024-06-30')].copy()
        df = df[(df.Cancelled == 0) & (df.Diverted == 0)].dropna(subset=['Tail_Number'])
        df['Departure'] = df.FlightDate + pd.to_timedelta(df.CRSDepTime // 100, unit='h') + pd.to_timedelta(df.CRSDepTime % 100, unit='m')
        arrival = df.FlightDate + pd.to_timedelta(df.CRSArrTime // 100, unit='h') + pd.to_timedelta(df.CRSArrTime % 100, unit='m')
        arrival += pd.to_timedelta((df.CRSArrTime < df.CRSDepTime).astype(int), unit='D')
        df['Arrival'] = arrival + pd.to_timedelta(df.ArrDelay, unit='m')
        actual_minutes = (df.ArrTime // 100 * 60 + df.ArrTime % 100) % 1440
        offset = (df.CRSArrTime // 100 * 60 + df.CRSArrTime % 100) - (df.CRSDepTime // 100 * 60 + df.CRSDepTime % 100) - df.CRSElapsedTime
        valid = offset.between(-180, 180) & (df.Arrival.dt.hour * 60 + df.Arrival.dt.minute == actual_minutes) & (df.Arrival.dt.normalize() == df.FlightDate) & (df.CRSArrTime >= df.CRSDepTime) & (df.Arrival.dt.hour >= 6) & (df.Arrival.dt.hour < 23)
        history = df.loc[valid, ['FlightDate','Tail_Number','Dest','Arrival','ArrDelay']].dropna().rename(columns={'Dest':'Origin','ArrDelay':'PreviousDelay'})
        history = history.drop_duplicates(['FlightDate','Tail_Number','Origin','Arrival'], keep=False)
        sample = df[df.Origin.isin(['EWR','JFK','LGA','ATL','ORD']) & df.ArrDel15.isin([0,1])].dropna(subset=['Departure']).copy()
        sample = pd.merge_asof(sample.sort_values('Departure'), history.sort_values('Arrival'), left_on='Departure', right_on='Arrival', by=['FlightDate','Tail_Number','Origin'], direction='backward', allow_exact_matches=False, suffixes=('', '_previous'))
        assert (sample.Arrival_previous.dropna() < sample.loc[sample.Arrival_previous.notna(), 'Departure']).all()
        sample['HistoryAvailable'] = sample.PreviousDelay.notna().astype(int)
        sample['Hour'] = sample.Departure.dt.hour
        sample['DayOfWeek'] = sample.FlightDate.dt.dayofweek
        sample['Month'] = sample.FlightDate.dt.month
        frames.append(sample[['Reporting_Airline','Origin','Dest','Hour','DayOfWeek','Month','Distance','CRSElapsedTime','FlightDate','ArrDel15','PreviousDelay','HistoryAvailable']])
        print('Processed', month, len(sample), flush=True)
    pd.DataFrame(logs).to_csv(out / 'data_audit.csv', index=False)
    sample = pd.concat(frames, ignore_index=True)
categorical = ['Reporting_Airline','Origin','Dest']
numeric = ['Hour','DayOfWeek','Month','Distance','CRSElapsedTime']
sample[categorical + numeric + ['FlightDate','ArrDel15','PreviousDelay','HistoryAvailable']].to_csv(out / 'cleaned.csv', index=False)
assert set(sample.Month) == set(range(1, 7)), 'Incomplete six-month dataset'
if os.environ.get('PREP_ONLY') == '1':
    raise SystemExit(0)
train = sample[sample.Month <= 4]
val = sample[sample.Month == 5]
test = sample[sample.Month == 6]
for c in ['Origin','Reporting_Airline','Hour','DayOfWeek','Month','HistoryAvailable']:
    rates = train.groupby(c).ArrDel15.agg(['mean','size'])
    rates.to_csv(out / f'eda_{c}.csv')
    rates['mean'].plot.bar(figsize=(10,4), title=f'Training delay rate by {c}')
    plt.ylabel('Delay fraction')
    plt.tight_layout()
    plt.savefig(out / f'eda_{c}.png')
    plt.close()
results = []
curves = []
validation = []
selected = []
for feature_set in ['schedule','enhanced']:
    nums = numeric + (['PreviousDelay','HistoryAvailable'] if feature_set == 'enhanced' else [])
    features = categorical + nums
    candidates = {'logistic': [LogisticRegression(C=c, max_iter=500, solver="liblinear") for c in [.1,1]], 'tree': [DecisionTreeClassifier(max_depth=d, random_state=42) for d in [4,6]], 'forest': [RandomForestClassifier(n_estimators=10, max_depth=d, random_state=42, n_jobs=2) for d in [4,6]]}
    if feature_set == 'schedule':
        candidates['majority'] = [DummyClassifier(strategy='most_frequent')]
    for name, models in candidates.items():
        best = None
        for model in models:
            prep = ColumnTransformer([('category', Pipeline([('fill', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical), ('numeric', SimpleImputer(strategy='median', keep_empty_features=True), nums)])
            pipe = Pipeline([('prep',prep),('model',model)])
            print(feature_set, name, model, flush=True)
            pipe.fit(train[features], train.ArrDel15)
            prob = pipe.predict_proba(val[features])[:,1]
            for threshold in ([.5] if name == 'majority' else [.2,.3,.4,.5,.6]):
                score = f1_score(val.ArrDel15, prob >= threshold, zero_division=0)
                validation.append({'features':feature_set,'model':name,'parameters':str(model),'threshold':threshold,'f1':score})
                if best is None or score > best[0]:
                    best = (score, threshold, pipe)
        score, threshold, pipe = best
        selected.append((feature_set,name,features,score,threshold,pipe))
winner = max((item for item in selected if item[1] != 'majority'), key=lambda item: item[3])
(out / 'selected_model.txt').write_text(f'{winner[0]}_{winner[1]}\nValidation F1: {winner[3]}\nThreshold: {winner[4]}\n')
pd.DataFrame(validation).to_csv(out / 'validation.csv', index=False)
for feature_set,name,features,score,threshold,pipe in selected:
    prob = pipe.predict_proba(test[features])[:,1]
    pred = prob >= threshold
    y = test.ArrDel15
    label = f'{feature_set}_{name}'
    fpr, tpr, _ = roc_curve(y, prob)
    curves.append((label, fpr, tpr))
    results.append({'features':feature_set,'model':name,'validation_f1':score,'threshold':threshold,'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,prob)})
    ConfusionMatrixDisplay.from_predictions(y,pred,labels=[0,1])
    plt.title(label + (' — synthetic test' if args.synthetic else ''))
    plt.tight_layout()
    plt.savefig(out / f'{label}_confusion.png')
    plt.close()
    joblib.dump({'pipeline':pipe,'threshold':threshold,'features':features},out / f'{label}.joblib')
    model = pipe.named_steps['model']
    if name != 'majority':
        values = model.coef_[0] if name == 'logistic' else model.feature_importances_
        importance = pd.DataFrame({'feature':pipe.named_steps['prep'].get_feature_names_out(),'value':values})
        importance['magnitude'] = importance.value.abs()
        importance.sort_values('magnitude',ascending=False).to_csv(out / f'{label}_importance.csv',index=False)
        importance.nlargest(12,'magnitude').sort_values('magnitude').plot.barh(x='feature',y='value',legend=False,figsize=(9,5))
        plt.title(label + (' — synthetic test' if args.synthetic else ''))
        plt.tight_layout()
        plt.savefig(out / f'{label}_importance.png')
        plt.close()
pd.DataFrame(results).to_csv(out / 'metrics.csv',index=False)
pd.DataFrame([{'split':name,'rows':len(part),'delay_rate':part.ArrDel15.mean(),'history_rate':part.HistoryAvailable.mean()} for name,part in [('train',train),('validation',val),('test',test)]]).to_csv(out / 'splits.csv',index=False)
print(pd.DataFrame(results).to_string(index=False))

metrics = pd.DataFrame(results)
metrics['label'] = metrics.features + '_' + metrics.model
suffix = ' — synthetic test only' if args.synthetic else ' — June 2024'
for metric in ['accuracy','precision','recall','f1','roc_auc']:
    ax = metrics.plot.bar(x='label',y=metric,legend=False,figsize=(9,5),rot=30)
    ax.set_ylim(0,1.08)
    ax.bar_label(ax.containers[0],fmt='%.3f')
    ax.set_title(metric.upper() + suffix)
    plt.tight_layout()
    plt.savefig(out / f'metric_{metric}.png',dpi=150)
    plt.close()
metrics.set_index('label')[['accuracy','precision','recall','f1','roc_auc']].plot.bar(figsize=(12,6),rot=25)
plt.ylim(0,1.05)
plt.title('Model comparison' + suffix)
plt.tight_layout()
plt.savefig(out / 'metrics_comparison.png',dpi=150)
plt.close()
for label,fpr,tpr in curves:
    plt.plot(fpr,tpr,label=label)
plt.plot([0,1],[0,1],linestyle='--')
plt.xlabel('False positive rate')
plt.ylabel('True positive rate')
plt.title('ROC curves' + suffix)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(out / 'roc_curves.png',dpi=150)
plt.close()
