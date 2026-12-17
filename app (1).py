import os
import pandas as pd
import plotly.express as px
import streamlit as st
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder

BURGUNDY, RED, GOLD, GREEN, CHARCOAL = '#74182D', '#B51F2B', '#D5AD27', '#007D65', '#383838'
PALET = [BURGUNDY, GOLD, GREEN, '#D45A1C', '#2869A8', '#858585', RED]
STATUS = {'Canceled': BURGUNDY, 'Not_Canceled': GREEN}

# features chosen by feature selection in the notebook
FITUR = ['no_of_weekend_nights', 'no_of_week_nights', 'required_car_parking_space', 'room_type_reserved',
         'lead_time', 'arrival_year', 'arrival_month', 'arrival_date', 'market_segment_type',
         'avg_price_per_room', 'no_of_special_requests']
CAT = ['room_type_reserved', 'market_segment_type']

st.set_page_config(page_title='Hotel Cancellation Dashboard', layout='wide')
st.markdown(f"""<style>
[data-testid="stSidebar"] {{background:{BURGUNDY};}}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label p, [data-testid="stSidebar"] h3 {{color:white;}}
[data-testid="stSidebar"] button {{background:{GOLD}; border:0;}}
[data-testid="stSidebar"] button p {{color:#222;}}
.judul {{background:{BURGUNDY}; color:white; padding:16px 22px; border-left:8px solid {GOLD};
        border-radius:6px; font:700 26px Georgia, serif; margin-bottom:12px;}}
[data-testid="stMetric"] {{border:1px solid #E5E1DC; border-top:4px solid {GOLD}; border-radius:8px; padding:12px;}}
h3 {{font-family:Georgia, serif; color:{BURGUNDY};}}

/* LUMOS DARK BACKGROUND */
.stApp {{
    background-color: #FFFFF;
    color: #F5E7C8;
}}

/* KPI CARDS */
.kpi-card {{
    background: #291D19;
    border: 1px solid #49342A;
    border-top: 3px solid var(--accent);
    border-radius: 9px;
    padding: 17px 18px;
    min-height: 135px;
    box-shadow: 0 5px 0 #120D0B, 0 9px 16px rgba(0,0,0,0.25);
    transition: 0.2s ease;
}}
.kpi-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 8px 18px rgba(0,0,0,0.35);
}}
.kpi-heading {{
    display: flex;
    align-items: center;
    gap: 9px;
    margin-bottom: 13px;
}}
.kpi-icon {{
    font-size: 18px;
    background: #3A2922;
    border-radius: 6px;
    padding: 5px 7px;
}}
.kpi-label {{
    color: #C8B89E;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.6px;
}}
.kpi-value {{
    color: var(--accent);
    font: 700 27px Georgia, serif;
    white-space: nowrap;
    letter-spacing: -0.5px;
}}
.kpi-note {{
    color: #968879;
    font-size: 10px;
    margin-top: 7px;
}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    path = 'hotel_reservations.csv'
    url = 'https://drive.google.com/uc?id=11iIlkzbY2g3tto3xCFebuLlsNygTLOUf'
    d = pd.read_csv(path if os.path.exists(path) else url)
    d['total_nights'] = d.no_of_weekend_nights + d.no_of_week_nights
    return d


@st.cache_resource(show_spinner='Training models, please wait...')
def train(d):
    X, y = d[FITUR], (d.booking_status == 'Canceled').astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    num = [c for c in FITUR if c not in CAT]
    idx = list(range(len(num), len(FITUR)))

    def build(model, smote):
        steps = [('prep', make_column_transformer(
            (StandardScaler(), num),
            (OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), CAT), sparse_threshold=0))]
        if smote:
            steps.append(('smote', SMOTENC(categorical_features=idx, random_state=42)))
        steps.append(('ohe', make_column_transformer((OneHotEncoder(handle_unknown='ignore'), idx),
                                                     remainder='passthrough', sparse_threshold=0)))
        steps.append(('model', model))
        return Pipeline(steps).fit(X_train, y_train)

    rf = lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    models = {'Random Forest + SMOTE': build(rf(), True), 'Random Forest': build(rf(), False),
              'Naive Bayes + SMOTE': build(GaussianNB(), True), 'Naive Bayes': build(GaussianNB(), False)}

    hasil, cm = [], {}
    for n, m in models.items():
        pred, prob = m.predict(X_test), m.predict_proba(X_test)[:, 1]
        cm[n] = confusion_matrix(y_test, pred)
        hasil.append({'Model': n, 'Accuracy': accuracy_score(y_test, pred), 'Precision': precision_score(y_test, pred),
                      'Recall': recall_score(y_test, pred), 'F1': f1_score(y_test, pred),
                      'AUC': roc_auc_score(y_test, prob)})
    return models, pd.DataFrame(hasil), cm


def show(fig, judul, tinggi=430):
    fig.update_layout(title=judul, template='plotly_white', font_color=CHARCOAL, title_font_color=BURGUNDY,
                      title_font_size=19, height=tinggi, legend_title_text='', margin=dict(l=10, r=10, t=60, b=90),
                      legend=dict(orientation='h', x=0.5, xanchor='center', y=-0.22))
    st.plotly_chart(fig, theme=None, config={'displayModeBar': False})


def rate_bar(d, col, judul, label, urut=True):
    t = pd.crosstab(d[col], d.booking_status, normalize='index')
    t = t.reindex(columns=['Canceled', 'Not_Canceled'], fill_value=0) * 100
    if urut:
        t = t.sort_values('Canceled')
    t.index = t.index.astype(str)
    fig = px.bar(t, orientation='h', color_discrete_map=STATUS, labels={'value': 'Percentage (%)'})
    fig.update_traces(texttemplate='%{x:.0f}%', textposition='inside', insidetextanchor='middle')
    fig.update_layout(uniformtext_minsize=11, uniformtext_mode='hide')
    fig.update_yaxes(title='', type='category')
    show(fig, judul)

    n = d[col].value_counts()
    cukup = t[t.index.isin(n[n >= 30].index.astype(str))].Canceled
    if len(cukup) > 1 and d.booking_status.nunique() > 1:
        st.caption(f'Highest risk: {label} **{cukup.idxmax()}**, {cukup.max():.0f}% canceled.')


def kartu(kolom, label, nilai, warna, catatan, icon, ukuran=27):
    kolom.markdown(f"""
    <div class="kpi-card" style="--accent:{warna}">
        <div class="kpi-heading">
            <span class="kpi-icon">{icon}</span>
            <span class="kpi-label">{label}</span>
        </div>
        <div class="kpi-value" style="font-size:{ukuran}px">{nilai}</div>
        <div class="kpi-note">{catatan}</div>
    </div>
    """, unsafe_allow_html=True)


df = load_data()
models, hasil, cm = train(df)

# ---------- sidebar ----------
ss = st.session_state
ss.setdefault('page', 1)


def reset():
    for k in ['Year', 'Month', 'Status', 'Meal Plan']:
        ss[k] = []
    ss.page = 1


def geser(n):
    ss.page += n


data = df
with st.sidebar:
    st.subheader('Filters')
    for label, col in [('Year', 'arrival_year'), ('Month', 'arrival_month'),
                       ('Status', 'booking_status'), ('Meal Plan', 'type_of_meal_plan')]:
        pilih = st.multiselect(label, sorted(df[col].unique()), key=label)
        if pilih:
            data = data[data[col].isin(pilih)]
    st.button('Reset Filters', on_click=reset, width='stretch')

    st.subheader('Pagination')
    per_page = st.selectbox('Rows per page', [25, 50, 100, 500])
    total = max(1, -(-len(data) // per_page))
    ss.page = min(max(ss.page, 1), total)
    a, b = st.columns(2)
    a.button('◀ Prev', on_click=geser, args=(-1,))
    b.button('Next ▶', on_click=geser, args=(1,))
    st.markdown(f"<p style='color:white'>Page {ss.page} / {total}</p>", unsafe_allow_html=True)

    st.subheader('Export')
    st.download_button('Download CSV', data.to_csv(index=False), 'hotel_filtered.csv')

st.markdown('<div class="judul">Hotel Revenue Management Dashboard</div>', unsafe_allow_html=True)
home, desc, batal, summ, tab_data, perf, predik = st.tabs(
    ['Home', 'Descriptive Charts', 'Cancellation Analysis', 'Summary', 'Data', 'Model Performance', 'Prediction'])

if data.empty:
    st.warning('No data for these filters. Click Reset Filters.')
    data = df

lost = data[data.booking_status == 'Canceled']

with home:
    a, b, c, d = st.columns(4, gap="medium")
    kartu(a, 'TOTAL BOOKINGS', f'{len(data):,}', GOLD, 'Active Records', '🏨')
    kartu(b, 'CANCELLATION RATE', f'{len(lost) / len(data):.2%}', RED, 'Canceled / Total', '⚠️')
    kartu(c, 'AVERAGE DAILY RATE', f'{data.avg_price_per_room.mean():,.2f}', GREEN, 'Average per Room', '💰')
    kartu(d, 'CANCELED BOOKING VALUE', f'{(lost.avg_price_per_room * lost.total_nights).sum():,.0f}', GOLD,
          'Estimated Booking Value', '📊', ukuran=21)
    t = data.assign(bulan=pd.to_datetime(dict(year=data.arrival_year, month=data.arrival_month, day=1)))
    t = t.groupby(['bulan', 'booking_status']).size().reset_index(name='jumlah')
    show(px.bar(t, x='bulan', y='jumlah', color='booking_status', color_discrete_map=STATUS,
                labels={'bulan': '', 'jumlah': 'Bookings'}), 'Monthly Arrivals', 450)

st.markdown("""
<div style="color:#291D19; font-family:Georgia;
            font-size:21px; font-weight:bold; margin-top:20px;">
    📖 Background
</div>
<div style="color:#291D19; font-size:14px; line-height:1.8;">
    Reservation cancellations can lead to lost revenue and make
    overbooking limits harder to set. This dashboard predicts
    cancellation risk using Naive Bayes and Random Forest,
    with and without SMOTE.
</div>

<div style="color:#291D19; font-family:Georgia;
            font-size:21px; font-weight:bold; margin-top:22px;">
    🗂️ Dataset
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div style="color:#291D19; font-size:14px; line-height:1.8;">
    <b style="color:#291D19;">{len(df):,} reservations</b> containing
    stay details, guest information, room types, market segments,
    prices, and booking status.
</div>
""", unsafe_allow_html=True)


with desc:
    a, b = st.columns(2)
    with a:
        orang = data[['no_of_adults', 'no_of_children']].sum()
        show(px.pie(values=orang.values, names=['Adults', 'Children'], hole=0.45,
                    color_discrete_sequence=PALET), 'Adults vs Children')
        adr = data.groupby('market_segment_type', as_index=False).avg_price_per_room.mean()
        show(px.bar(adr, x='market_segment_type', y='avg_price_per_room', color='market_segment_type',
                    color_discrete_sequence=PALET), 'Average Daily Rate by Market Segment')
    with b:
        show(px.histogram(data, x='total_nights', color_discrete_sequence=[GOLD]), 'Total Nights Distribution')
        musim = data.arrival_month.map(lambda m: ['Winter', 'Spring', 'Summer', 'Autumn'][m % 12 // 3])
        v = musim.value_counts()
        show(px.pie(values=v.values, names=v.index, hole=0.45, color_discrete_sequence=PALET),
             'Guests by Season')

with batal:
    jarak = data.assign(jarak=pd.cut(data.lead_time, [-1, 30, 90, 180, 365, 999],
                        labels=['0-30 days', '31-90 days', '91-180 days', '181-365 days', '> 1 year']).astype(str))
    urutan = ['0-30 days', '31-90 days', '91-180 days', '181-365 days', '> 1 year']
    jarak['jarak'] = pd.Categorical(jarak.jarak, urutan, ordered=True).remove_unused_categories()
    a, b = st.columns(2, gap='large')
    with a:
        rate_bar(jarak, 'jarak', 'How Far Ahead Do Guests Book?', 'lead time', urut=False)
        rate_bar(data, 'no_of_special_requests', 'Number of Special Requests', 'special requests', urut=False)
    with b:
        rate_bar(data, 'market_segment_type', 'Where Do Bookings Come From?', 'segment')
        rate_bar(data, 'room_type_reserved', 'Room Type', 'room')

    a, b = st.columns(2, gap='large')
    with a:
        adr = data.groupby('booking_status', as_index=False).avg_price_per_room.mean()
        fig = px.bar(adr, x='booking_status', y='avg_price_per_room', color='booking_status',
                     color_discrete_map=STATUS, text_auto='.1f',
                     labels={'booking_status': '', 'avg_price_per_room': 'Average price'})
        show(fig, 'Average Daily Rate by Status')
    with b:
        show(px.scatter(data.sample(min(3000, len(data)), random_state=42), x='lead_time', y='avg_price_per_room',
                        color='booking_status', color_discrete_map=STATUS, opacity=0.5),
             'Lead Time vs Daily Rate (sample)')
    show(px.histogram(data, x='lead_time', color='booking_status', nbins=15, barnorm='percent',
                      color_discrete_map=STATUS), 'Booking Status by Lead Time (%)')

with summ:
    s = data.describe(include='all').T
    s['missing'] = data.isna().sum()
    st.dataframe(s.astype(str).replace('nan', ''), height=780)

with tab_data:
    awal = (ss.page - 1) * per_page
    st.dataframe(data.iloc[awal:awal + per_page], hide_index=True, height=600)

with perf:
    st.caption('Calculated on the test data (20%), not affected by filters.')
    st.dataframe(hasil.round(4), hide_index=True)
    show(px.bar(hasil.melt('Model'), x='Model', y='value', color='variable', barmode='group',
                color_discrete_sequence=PALET), 'Model Comparison')
    m = st.selectbox('Confusion matrix for', list(models))
    show(px.imshow(cm[m], text_auto=True, x=['Not_Canceled', 'Canceled'], y=['Not_Canceled', 'Canceled'],
                   labels={'x': 'Predicted', 'y': 'Actual'}, color_continuous_scale=['#FFFFFF', BURGUNDY]), m)


def risiko(p):
    return 'High' if p > 0.7 else 'Medium' if p > 0.4 else 'Low'


with predik:
    pilih = st.multiselect('Choose prediction models', list(models), default=['Random Forest + SMOTE'])
    batas = st.slider('Probability threshold for cancellation', 0.1, 0.9, 0.5, 0.05)
    cara = st.radio('Input method', ['Manual input', 'Upload CSV'], horizontal=True)

    if not pilih:
        st.info('Choose at least one model.')

    elif cara == 'Manual input':
        with st.form('baru'):
            kolom = st.columns(3)
            isi = {}
            for i, f in enumerate(FITUR):
                with kolom[i % 3]:
                    if f in CAT:
                        isi[f] = st.selectbox(f, sorted(df[f].unique()))
                    elif f == 'required_car_parking_space':
                        isi[f] = st.selectbox(f, [0, 1])
                    else:
                        tipe = float if f == 'avg_price_per_room' else int
                        isi[f] = st.number_input(f, min_value=tipe(0 if f != 'arrival_year' else 2017),
                                                 value=tipe(df[f].median()))
            kirim = st.form_submit_button('Predict Cancellation', type='primary')

        if kirim:
            x = pd.DataFrame([isi])
            out = []
            for n in pilih:
                p = models[n].predict_proba(x)[0, 1]
                out.append({'Model': n, 'Cancel Probability': p,
                            'Prediction': 'Canceled' if p >= batas else 'Not_Canceled', 'Risk': risiko(p)})
            for kol, r in zip(st.columns(len(out)), out):
                kol.metric(r['Model'], f"{r['Cancel Probability']:.1%}")
                (kol.error if r['Prediction'] == 'Canceled' else kol.success)(f"{r['Prediction']} ({r['Risk']} risk)")
            ss.riwayat = ss.get('riwayat', []) + [{**isi, **r} for r in out]

        if ss.get('riwayat'):
            st.subheader('Prediction History')
            h = pd.DataFrame(ss.riwayat)
            st.dataframe(h, hide_index=True)
            st.download_button('Download history', h.to_csv(index=False), 'prediction_history.csv')

    else:
        st.download_button('Download template CSV', df[FITUR].head(3).to_csv(index=False), 'template.csv')
        file = st.file_uploader('Upload new data', type='csv')
        if file:
            baru = pd.read_csv(file)
            kurang = [f for f in FITUR if f not in baru.columns]
            if kurang:
                st.error(f'Missing columns: {", ".join(kurang)}')
            elif baru[FITUR].isna().any().any():
                st.error('Some cells are empty. Fill them in and upload again.')
            else:
                for n in pilih:
                    p = models[n].predict_proba(baru[FITUR])[:, 1]
                    baru[f'Prob {n}'] = p.round(4)
                    baru[f'Prediction {n}'] = ['Canceled' if v >= batas else 'Not_Canceled' for v in p]
                st.dataframe(baru, hide_index=True)
                st.download_button('Download results', baru.to_csv(index=False), 'prediction_results.csv')
