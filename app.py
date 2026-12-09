from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='California Organic Waste | Team 10', page_icon='🌱', layout='wide')
@st.cache_resource
def load_models():
    return joblib.load(ROOT / 'models.joblib')
@st.cache_data
def read(name):
    return pd.read_csv(ROOT / (name + '.csv'))
bundle = load_models()
models, features, threshold = bundle['models'], bundle['features'], bundle['threshold']
meta = json.loads((ROOT/'metadata.json').read_text())
reg, cls = read('regression_results'), read('classification_results')
st.title('California Organic Waste Analytics')
st.caption('UCI · BANA 212 · Team 10 | Reported recycling and composting outflows, 2024 Q2–2026 Q2')
a,b,c,d=st.tabs(['Executive Summary','Descriptive Analytics','Model Performance','Interactive Prediction'])
with a:
    cols=st.columns(4)
    for col,(label,value) in zip(cols,[('Sender jurisdictions',meta['senders']),('Cleaned records',meta['rows']),('Model-ready observations',meta['model_rows']),('RF classification accuracy',f"{cls.iloc[-1]['Accuracy']:.2%}")]):
        col.metric(label, f'{value:,}' if isinstance(value,int) else value)
    st.subheader('Business problem')
    st.write('Uncertain organic waste volumes complicate transport, staffing and processing plans. We use reported CalRecycle outflows to forecast tonnage and flag high-volume sender–material combinations.')
    st.subheader('Approach and findings')
    st.write('Models use recent tonnage, year, quarter and material indicators. We trained on target quarters before 2026 (1,090 observations) and tested on 2026 Q1–Q2 (457 observations).')
    st.write('The historical baseline achieved the lowest MAE (973.08 tons). Random Forest Classification identified 111 of 119 elevated cases versus 109 for the baseline, with 11 false alerts each.')
    st.subheader('Recommendation')
    st.write('Use the latest observed quarter for routine forecasts and Random Forest for high-volume alerts that receive human review. Alerts do not establish capacity shortages or realized savings.')
with b:
    st.subheader('Cleaned reporting records')
    mat=read('materials'); st.plotly_chart(px.bar(mat,x='Material',y='Records',color_discrete_sequence=['#287D65']),use_container_width=True)
    st.caption('Green Waste has the largest record count. Record counts reflect reporting frequency, not the proportion of tonnage.')
    q=read('quarterly'); q['Period']=q.Year.astype(str)+' Q'+q.Quarter.astype(str)
    st.plotly_chart(px.line(q,x='Period',y='Tons Sent',markers=True),use_container_width=True)
    st.caption('The chart sums reported tonnage in the cleaned recycling/composting records for each quarter. It does not represent all waste generated in California or establish processing capacity.')
with c:
    st.subheader('Quantity forecasting')
    st.dataframe(reg.style.format({'MAE':'{:,.2f}','RMSE':'{:,.2f}','R2':'{:.4f}'}),hide_index=True,use_container_width=True)
    st.plotly_chart(px.bar(reg,x='Model',y=['MAE','RMSE'],barmode='group',labels={'value':'Error (tons)','variable':'Metric'}),use_container_width=True)
    st.caption('Lower error is better. The historical baseline outperforms both fitted regression models on the holdout.')
    st.subheader('Elevated-outflow classification')
    st.dataframe(cls.style.format({**{k:'{:.2%}' for k in ['Accuracy','Precision','Recall','F1']},'ROC AUC':'{:.4f}'}),hide_index=True,use_container_width=True)
    st.plotly_chart(px.bar(cls,x='Model',y=['Accuracy','Precision','Recall'],barmode='group'),use_container_width=True)
    st.caption('Random Forest leads on the selected operating metrics at the 0.50 cutoff; the baseline has slightly higher AUC.')
    roc=read('roc'); fig=px.line(roc,x='FPR',y='TPR',color='Model'); fig.add_shape(type='line',x0=0,y0=0,x1=1,y1=1,line=dict(dash='dash',color='gray')); st.plotly_chart(fig,use_container_width=True)
    st.caption('ROC curves compare ranking across thresholds. The baseline uses current-quarter tonnage as its score.')
    mode=st.radio('Feature importance model',['Classification','Regression'],horizontal=True)
    imp=read('rf_class_importance' if mode=='Classification' else 'rf_reg_importance'); st.plotly_chart(px.bar(imp.sort_values('Importance'),x='Importance',y='Feature',orientation='h'),use_container_width=True)
    st.caption('Importance measures model reliance, not causation.')
    st.subheader('Model settings (fixed, not optimized)')
    st.table(pd.DataFrame([['Linear Regression','Ordinary least squares; log target'],['Logistic Regression','StandardScaler; max_iter=1000'],['Decision Tree','Gini; depth 8; minimum leaf 20; seed 42'],['Random Forest Regression','100 trees; depth 6; minimum leaf 5; sqrt features; seed 42'],['Random Forest Classification','Same forest settings; entropy criterion']],columns=['Model','Settings']))
with d:
    st.subheader('Forecast one sender–material combination')
    st.caption('Enter two consecutive observed quarters. The year and quarter refer to the latest observed quarter, not the target. The app loads saved models and does not train them.')
    task=st.radio('Prediction task',['Quantity forecasting','Elevated-outflow classification'],horizontal=True)
    options=['Historical Baseline']+(['Linear Regression','Random Forest Regression'] if task=='Quantity forecasting' else ['Logistic Regression','Decision Tree','Random Forest Classification'])
    method=st.selectbox('Model',options)
    col1,col2=st.columns(2)
    with col1:
        current=st.number_input('Current-quarter tons',min_value=0.0,value=6500.0,step=100.0)
        year=st.number_input('Current year',min_value=2024,max_value=2030,value=2026,step=1)
    with col2:
        prior=st.number_input('Previous-quarter tons',min_value=0.0,value=5800.0,step=100.0)
        quarter=st.selectbox('Current quarter',[1,2,3,4],index=1)
    material=st.selectbox('Material subcategory',['Green Waste','Biosolids','Compost','Food Waste','Mixed Organics','Other Organics'])
    row={f:0 for f in features}; row.update(Year=int(year),Quarter=int(quarter),log_tons=np.log1p(current),log_lag1=np.log1p(prior))
    key='sub_'+material.replace(' ','_')
    if key in row: row[key]=1
    X=pd.DataFrame([row],columns=features)
    target_year=int(year)+(quarter==4); target_quarter=quarter%4+1
    st.write(f'Forecast target: **{target_year} Q{target_quarter}**')
    if st.button('Generate prediction',type='primary'):
        if task=='Quantity forecasting':
            pred=current if method=='Historical Baseline' else max(0,float(np.expm1(models[method].predict(X)[0])))
            st.metric('Predicted next-quarter tons',f'{pred:,.2f}')
        elif method=='Historical Baseline':
            st.metric('Historical baseline alert','Elevated' if current>threshold else 'Not elevated')
        else:
            prob=float(models[method].predict_proba(X)[0,1]); st.metric('Estimated elevated-outflow probability',f'{prob:.2%}'); st.write('**Alert:** '+('Elevated' if prob>=0.5 else 'Not elevated'))
        st.caption(f'Elevated means above {threshold:,.2f} tons. ML alert cutoff: 50%. Predictions are illustrative decision support, especially outside the evaluated period.')
st.divider()
st.caption('Source: CalRecycle California Waste Outflows, November 2026 download. Models and metrics reproduced from Team 10 final notebook. No capacity or cost data included.')
