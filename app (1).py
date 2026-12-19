import json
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

C = dict(gold='#E0B84C', red='#E5484D', green='#3FA98B', orange='#E8833A',
         bg='#1B262C', panel='#26363E', text='#F3E9D2')
if os.path.exists('colors.json'):
    C.update(json.load(open('colors.json')))
C.update({k: st.session_state[f'c_{k}'] for k in C if f'c_{k}' in st.session_state})

GOLD, RED, GREEN, ORANGE, BG, PANEL, IVORY = (C[k] for k in ['gold', 'red', 'green', 'orange', 'bg', 'panel', 'text'])


def mix(a, b, t):
    x, y = [[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in (a, b)]
    return '#' + ''.join(f'{round(i * t + j * (1 - t)):02x}' for i, j in zip(x, y))


BURGUNDY, MUTED, LINE = '#74182D', mix(IVORY, BG, 0.6), mix(IVORY, BG, 0.16)
PALET = [RED, GOLD, GREEN, ORANGE, '#4F8FCB', MUTED, BURGUNDY]
STATUS = {'Canceled': RED, 'Not_Canceled': GREEN}

# features chosen by feature selection in the notebook
FITUR = ['no_of_weekend_nights', 'no_of_week_nights', 'required_car_parking_space', 'room_type_reserved',
         'lead_time', 'arrival_year', 'arrival_month', 'arrival_date', 'market_segment_type',
         'avg_price_per_room', 'no_of_special_requests']
CAT = ['room_type_reserved', 'market_segment_type']

st.set_page_config(page_title='Hotel Cancellation Dashboard', layout='wide')
st.markdown(f"""<style>
.stApp {{background:{BG}; color:{IVORY};}}
header[data-testid="stHeader"] {{background:transparent;}}
[data-testid="stHorizontalBlock"], [data-testid="stVerticalBlock"] {{gap:0.7rem;}}
.block-container {{padding:1.2rem 2.4rem 2rem; max-width:none;}}
[data-testid="stSidebarUserContent"] {{padding-left:1rem; padding-right:1rem;}}
.stApp p, .stApp label, .stApp li {{color:{IVORY};}}
[data-testid="stCaptionContainer"] p {{color:{MUTED};}}

/* sidebar */
[data-testid="stSidebar"] {{background:color-mix(in srgb, {BG} 88%, white); border-right:2px solid {GOLD}55;}}
[data-testid="stSidebar"] h3 {{color:{GOLD}; font:700 13px Georgia, serif; letter-spacing:1.6px; text-transform:uppercase;}}
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadio"] > div {{width:100%;}}
[data-testid="stSidebar"] [role="radiogroup"] {{width:100%; gap:0; flex-direction:column; align-items:stretch;
                                               border-radius:8px; overflow:hidden;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{background:#EDE6D3; border-radius:0; margin:0; padding:10px 14px;
                                               width:100%; box-sizing:border-box; border-bottom:1px solid #D4CBB4;}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:not(:has([data-testid="stMarkdownContainer"])) {{display:none;}}
[data-testid="stSidebar"] [role="radiogroup"] label p {{color:{BG}; font-weight:600; font-size:14px; white-space:nowrap;}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:{GOLD};}}
.stApp [data-testid^="stBaseButton"] {{background:{GOLD}; border:0; border-radius:7px;}}
.stApp [data-testid^="stBaseButton"] p {{color:{BG}; font-weight:600;}}

/* header */
.topbar {{display:flex; align-items:center; gap:18px; background:linear-gradient(90deg, color-mix(in srgb, {PANEL} 90%, white), {BG});
         border:1px solid {LINE}; border-bottom:3px solid {GOLD}; border-radius:10px; padding:10px 18px; margin-bottom:14px;}}
.b1 {{color:{GOLD}; font:700 15px Georgia, serif; letter-spacing:3px;}}
.b2 {{color:{IVORY}; font:700 34px/1.1 Georgia, serif; letter-spacing:1px;}}
.title {{flex:1; text-align:center; background:#2F4A57; color:{GOLD}; font:700 23px Georgia, serif;
        letter-spacing:1px; padding:10px 20px; border-radius:6px;}}
.vd {{color:{MUTED}; font-size:12px; letter-spacing:1px; margin-top:3px;}}
.vd b {{color:{GOLD};}}
.valid {{border:1px solid {GOLD}; border-radius:6px; padding:5px 14px; text-align:center; color:{MUTED}; font-size:11px;}}
.valid b {{display:block; color:{GOLD}; font-size:13px;}}
.phead {{display:inline-flex; align-items:center; gap:12px; background:linear-gradient(90deg, color-mix(in srgb, {PANEL} 90%, white), {PANEL});
        border:1px solid {LINE}; border-left:5px solid {GOLD}; border-radius:8px; padding:9px 22px;
        color:{GOLD}; font:700 26px Georgia, serif;}}
.pnote {{color:{MUTED}; font-size:13px; margin:8px 0 16px;}}

/* panels */
[class*="st-key-panel"] {{background:linear-gradient(160deg, color-mix(in srgb, {PANEL} 92%, white), {PANEL}); border:1px solid {LINE};
                          border-radius:10px; padding:6px 10px;}}
[data-testid="stForm"] {{background:{PANEL}; border:1px solid {LINE}; border-radius:10px;}}
[data-testid="stMetric"] {{background:{PANEL}; border-left:4px solid {GOLD}; border-radius:8px; padding:12px;}}
.info {{background:{PANEL}; border:1px solid {LINE}; border-left:4px solid {GOLD}; border-radius:8px; padding:14px 18px;}}
.info h4 {{color:{GOLD}; font-family:Georgia, serif; margin:0 0 6px;}}
.info p {{font-size:14px; line-height:1.7; margin:0;}}

/* kpi */
.kpi {{background:linear-gradient(160deg, color-mix(in srgb, {PANEL} 92%, white), {PANEL}); border:1px solid {LINE}; border-top:4px solid var(--c);
      border-radius:10px; padding:15px 18px; min-height:130px; box-shadow:0 5px 0 #121B20;}}
.kh {{display:flex; align-items:center; gap:9px; margin-bottom:12px;}}
.ki {{font-size:17px; background:{BG}; border-radius:6px; padding:4px 7px;}}
.kl {{color:{MUTED}; font-size:11px; font-weight:600; letter-spacing:.7px;}}
.kv {{color:var(--c); font:700 28px Georgia, serif; white-space:nowrap;}}
.kn {{color:{MUTED}; font-size:11px; margin-top:6px;}}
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


LOGO = ('<svg width="76" height="76" viewBox="0 0 64 64"><circle cx="32" cy="32" r="29" fill="#1B262C" stroke="#E0B84C" '
        'stroke-width="3"/><circle cx="32" cy="32" r="23" fill="none" stroke="#E0B84C" stroke-dasharray="2 3"/>'
        '<rect x="21" y="19" width="22" height="26" fill="#E0B84C"/><g fill="#1B262C"><rect x="26" y="24" width="4" height="4"/>'
        '<rect x="34" y="24" width="4" height="4"/><rect x="26" y="31" width="4" height="4"/>'
        '<rect x="34" y="31" width="4" height="4"/><rect x="29" y="38" width="6" height="7"/></g></svg>')
LOGO = LOGO.replace('#1B262C', BG).replace('#E0B84C', GOLD)
PN = [0]


def show(fig, judul, tinggi=430, nota=None, leg=True):
    fig.update_layout(title=dict(text=judul, x=0.01), template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', font_color=IVORY, title_font_color=GOLD, title_font_size=19,
                      title_font_family='Georgia', height=tinggi, legend_title_text='', showlegend=leg,
                      margin=dict(l=10, r=10, t=90, b=30),
                      legend=dict(orientation='h', x=0.01, xanchor='left', y=1.02, yanchor='bottom'))
    fig.update_xaxes(gridcolor=LINE, automargin=True)
    fig.update_yaxes(gridcolor=LINE, automargin=True)
    for ax in (fig.layout.xaxis, fig.layout.yaxis):
        if ax.title.text:
            ax.title.text = ax.title.text.replace('_', ' ').title().replace('(%)', '(%)')
    PN[0] += 1
    with st.container(border=True, key=f'panel{PN[0]}'):
        st.plotly_chart(fig, theme=None, config={'displayModeBar': False})
        if nota:
            st.caption(nota)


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

    n = d[col].value_counts()
    cukup = t[t.index.isin(n[n >= 30].index.astype(str))].Canceled
    nota = None
    if len(cukup) > 1 and d.booking_status.nunique() > 1:
        nota = f'Highest risk: {label} **{cukup.idxmax()}**, {cukup.max():.0f}% canceled.'
    show(fig, judul, nota=nota)


def kartu(kolom, label, nilai, warna, nota, icon, tam=28):
    kolom.markdown(f'<div class="kpi" style="--c:{warna}"><div class="kh"><span class="ki">{icon}</span>'
                   f'<span class="kl">{label}</span></div><div class="kv" style="font-size:{tam}px">{nilai}</div>'
                   f'<div class="kn">{nota}</div></div>', unsafe_allow_html=True)


def header(icon, teks, nota):
    st.markdown(f'<div class="phead"><span>{icon}</span><span>{teks}</span></div><div class="pnote">{nota}</div>',
                unsafe_allow_html=True)


df = load_data()
models, hasil, cm = train(df)

# ---------- sidebar ----------
ss = st.session_state
ss.setdefault('page', 1)
PAGES = ['Home', 'Descriptive Charts', 'Cancellation Analysis', 'Summary', 'Data', 'Model Performance', 'Prediction']
ICON = dict(zip(PAGES, ['🏠', '📊', '⚠️', '📈', '🗂️', '🎯', '🔮']))


def reset():
    for k in ['Year', 'Month', 'Status', 'Meal Plan']:
        ss[k] = []
    ss.page = 1


def geser(n):
    ss.page += n


data = df
with st.sidebar:
    st.subheader('Menu')
    page = st.radio('Menu', PAGES, format_func=lambda p: f'{ICON[p]}  {p}', label_visibility='collapsed')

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
    st.markdown(f'<p style="color:{IVORY}">Page {ss.page} / {total}</p>', unsafe_allow_html=True)

    st.subheader('Export')
    st.download_button('Download CSV', data.to_csv(index=False), 'hotel_filtered.csv')

    st.subheader('Theme')
    with st.expander('Customize colors'):
        for k, nama in [('gold', 'Accent (gold)'), ('red', 'Canceled (red)'), ('green', 'Not canceled (green)'),
                        ('orange', 'Highlight (orange)'), ('bg', 'Background'), ('panel', 'Panels'), ('text', 'Text')]:
            st.color_picker(nama, C[k], key=f'c_{k}')
        st.button('Reset colors', on_click=lambda: [ss.pop(f'c_{k}', None) for k in C])

ts = pd.to_datetime(dict(year=df.arrival_year, month=df.arrival_month, day=1))
st.markdown(f'<div class="topbar">{LOGO}<div><div class="b1">REVENUE MANAGEMENT</div>'
            f'<div class="b2">HOTEL RESERVATIONS</div>'
            f'<div class="vd">DATA VALID · <b>{ts.min():%b %Y} – {ts.max():%b %Y}</b></div></div></div>',
            unsafe_allow_html=True)

if data.empty:
    st.warning('No data for these filters. Click Reset Filters.')
    data = df

lost = data[data.booking_status == 'Canceled']

if page == 'Home':
    header('🏠', 'Home', 'Overview: bookings, cancellations, and revenue at risk')
    a, b, c, d = st.columns(4, gap='small')
    kartu(a, 'TOTAL BOOKINGS', f'{len(data):,}', GOLD, 'Active Records', '🏨')
    kartu(b, 'CANCELLATION RATE', f'{len(lost) / len(data):.2%}', RED, 'Canceled / Total', '⚠️')
    kartu(c, 'AVERAGE DAILY RATE', f'{data.avg_price_per_room.mean():,.2f}', GREEN, 'Average per Room', '💰')
    kartu(d, 'CANCELED BOOKING VALUE', f'{(lost.avg_price_per_room * lost.total_nights).sum():,.0f}', ORANGE,
          'Estimated Booking Value', '📊', tam=22)
    t = data.assign(bulan=pd.to_datetime(dict(year=data.arrival_year, month=data.arrival_month, day=1)))
    t = t.groupby(['bulan', 'booking_status']).size().reset_index(name='jumlah')
    show(px.bar(t, x='bulan', y='jumlah', color='booking_status', color_discrete_map=STATUS,
                labels={'bulan': '', 'jumlah': 'Bookings'}), 'Monthly Arrivals', 450)
    a, b = st.columns(2, gap='small')
    a.markdown('<div class="info"><h4>📖 Background</h4><p>Reservation cancellations can lead to lost revenue and '
               'make overbooking limits harder to set. This dashboard predicts cancellation risk using Naive Bayes '
               'and Random Forest, with and without SMOTE.</p></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="info"><h4>🗂️ Dataset</h4><p><b>{len(df):,} reservations</b> containing stay details, '
               'guest information, room types, market segments, prices, and booking status.</p></div>',
               unsafe_allow_html=True)

if page == 'Descriptive Charts':
    header('📊', 'Descriptive Charts', 'Overview: guests, length of stay, seasons, and average rates by market segment')
    a, b = st.columns(2)
    with a:
        orang = data[['no_of_adults', 'no_of_children']].sum()
        show(px.pie(values=orang.values, names=['Adults', 'Children'], hole=0.45,
                    color_discrete_sequence=PALET), 'Adults vs Children')
        adr = data.groupby('market_segment_type', as_index=False).avg_price_per_room.mean()
        show(px.bar(adr, x='market_segment_type', y='avg_price_per_room', color='market_segment_type',
                    color_discrete_sequence=PALET, text_auto='.0f',
                    labels={'market_segment_type': '', 'avg_price_per_room': 'Average Daily Rate'}),
             'Average Daily Rate by Market Segment', leg=False)
    with b:
        show(px.histogram(data, x='total_nights', color_discrete_sequence=[GOLD]), 'Total Nights Distribution')
        musim = data.arrival_month.map(lambda m: ['Winter', 'Spring', 'Summer', 'Autumn'][m % 12 // 3])
        v = musim.value_counts()
        show(px.pie(values=v.values, names=v.index, hole=0.45, color_discrete_sequence=PALET),
             'Guests by Season')

if page == 'Cancellation Analysis':
    header('⚠️', 'Cancellation Analysis', 'Analysis: cancellation rates, room bookings and lead-time behavior')
    jarak = data.assign(jarak=pd.cut(data.lead_time, [-1, 30, 90, 180, 365, 999],
                        labels=['0-30 days', '31-90 days', '91-180 days', '181-365 days', '> 1 year']).astype(str))
    urutan = ['0-30 days', '31-90 days', '91-180 days', '181-365 days', '> 1 year']
    jarak['jarak'] = pd.Categorical(jarak.jarak, urutan, ordered=True).remove_unused_categories()
    a, b = st.columns(2, gap='small')
    with a:
        rate_bar(jarak, 'jarak', 'How Far Ahead Do Guests Book?', 'lead time', urut=False)
        rate_bar(data, 'no_of_special_requests', 'Number of Special Requests', 'special requests', urut=False)
    with b:
        rate_bar(data, 'market_segment_type', 'Where Do Bookings Come From?', 'segment')
        rate_bar(data, 'room_type_reserved', 'Room Type', 'room')

    a, b = st.columns(2, gap='small')
    with a:
        adr = data.groupby('booking_status', as_index=False).avg_price_per_room.mean()
        fig = px.bar(adr, x='booking_status', y='avg_price_per_room', color='booking_status',
                     color_discrete_map=STATUS, text_auto='.1f',
                     labels={'booking_status': '', 'avg_price_per_room': 'Average price'})
        fig.update_traces(textposition='inside', textfont_color='white')
        show(fig, 'Average Daily Rate by Status', leg=False)
    with b:
        show(px.scatter(data.sample(min(3000, len(data)), random_state=42), x='lead_time', y='avg_price_per_room',
                        color='booking_status', color_discrete_map=STATUS, opacity=0.5),
             'Lead Time vs Daily Rate (sample)')
    show(px.histogram(data, x='lead_time', color='booking_status', nbins=15, barnorm='percent',
                      color_discrete_map=STATUS), 'Booking Status by Lead Time (%)')

if page == 'Summary':
    header('📈', 'Summary', 'Summary statistics of every field in the dataset')
    s = data.describe(include='all').T
    s['missing'] = data.isna().sum()
    st.dataframe(s.astype(str).replace('nan', ''), height=780)

if page == 'Data':
    header('🗂️', 'Data', 'Dataset preview, follows the filters and pagination in the left panel')
    awal = (ss.page - 1) * per_page
    st.dataframe(data.iloc[awal:awal + per_page], hide_index=True, height=600)

if page == 'Model Performance':
    header('🎯', 'Model Performance', 'Naive Bayes vs Random Forest, with and without SMOTE')
    st.caption('Calculated on the test data (20%), not affected by filters.')
    st.dataframe(hasil.round(4), hide_index=True)
    show(px.bar(hasil.melt('Model'), x='Model', y='value', color='variable', barmode='group',
                color_discrete_sequence=PALET), 'Model Comparison')
    m = st.selectbox('Confusion matrix for', list(models))
    show(px.imshow(cm[m], text_auto=True, x=['Not_Canceled', 'Canceled'], y=['Not_Canceled', 'Canceled'],
                   labels={'x': 'Predicted', 'y': 'Actual'}, color_continuous_scale=[PANEL, RED]), m)


def risiko(p):
    return 'High' if p > 0.7 else 'Medium' if p > 0.4 else 'Low'


if page == 'Prediction':
    header('🔮', 'Prediction', 'Predict cancellation risk for a new booking')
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
