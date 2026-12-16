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
SAND = '#D9CBB0'
STATUS = {'Batal': BURGUNDY, 'Jadi datang': SAND}

# fitur hasil feature selection di notebook
FITUR = ['no_of_weekend_nights', 'no_of_week_nights', 'required_car_parking_space', 'room_type_reserved',
         'lead_time', 'arrival_year', 'arrival_month', 'arrival_date', 'market_segment_type',
         'avg_price_per_room', 'no_of_special_requests']
CAT = ['room_type_reserved', 'market_segment_type']

st.set_page_config(page_title='Buku Reservasi', layout='wide')
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@500;600&display=swap');
h1, h2, h3, [data-testid="stMetricValue"] {{font-family:Lora, Georgia, serif !important;}}
h1 {{color:{BURGUNDY}; border-bottom:3px double {GOLD}; padding-bottom:10px;}}
[data-testid="stSidebar"] {{background:#F6F1E7;}}
[data-testid="stMetric"] {{border-left:3px solid {GOLD}; padding-left:14px;}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    path = 'hotel_reservations.csv'
    url = 'https://drive.google.com/uc?id=11iIlkzbY2g3tto3xCFebuLlsNygTLOUf'
    d = pd.read_csv(path if os.path.exists(path) else url)
    d['total_nights'] = d.no_of_weekend_nights + d.no_of_week_nights
    return d


@st.cache_resource(show_spinner='Melatih model, tunggu sebentar...')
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


BULAN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des']


def show(fig, judul):
    fig.update_layout(title=judul, template='simple_white', font_color=CHARCOAL, title_font_family='Georgia',
                      legend_title_text='', height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, theme=None, config={'displayModeBar': False})


def rate(d, col, judul, label, urut=True):
    t = d.groupby(col, observed=True).batal.agg(['mean', 'size'])
    if urut:
        t = t.sort_values('mean')
    fig = px.bar(x=t['mean'] * 100, y=t.index.astype(str), orientation='h', text_auto='.0f',
                 color_discrete_sequence=[BURGUNDY], labels={'x': 'Persen batal', 'y': ''})
    show(fig, judul)
    cukup = t[t['size'] >= 30]
    if len(cukup) > 1 and d.batal.nunique() > 1:
        top = cukup['mean'].idxmax()
        st.caption(f"Paling rawan: {label} **{top}**, {cukup['mean'].max():.0%} batal "
                   f"dari {cukup.loc[top, 'size']:,.0f} reservasi.")


df = load_data()
models, hasil, cm = train(df)

with st.sidebar:
    st.subheader('Saring data')
    tahun = st.multiselect('Tahun kedatangan', sorted(df.arrival_year.unique()), placeholder='Semua tahun')
    bulan = st.multiselect('Bulan', list(range(1, 13)), format_func=lambda m: BULAN[m - 1], placeholder='Semua bulan')
    segmen = st.multiselect('Asal pemesanan', sorted(df.market_segment_type.unique()), placeholder='Semua segmen')

data = df.copy()
for col, pilih in [('arrival_year', tahun), ('arrival_month', bulan), ('market_segment_type', segmen)]:
    if pilih:
        data = data[data[col].isin(pilih)]
if data.empty:
    st.sidebar.warning('Tidak ada data untuk saringan ini, jadi semua data ditampilkan.')
    data = df.copy()
data['batal'] = (data.booking_status == 'Canceled').astype(int)
data['status'] = data.batal.map({1: 'Batal', 0: 'Jadi datang'})
data['nilai'] = data.avg_price_per_room * data.total_nights

st.title('Buku Reservasi: siapa yang bakal batal?')
ringkas, pola, tabel, model_tab, cek = st.tabs(
    ['Ringkasan', 'Pola pembatalan', 'Data', 'Seberapa akurat', 'Cek reservasi baru'])

with ringkas:
    st.subheader(f'{data.batal.mean():.0%} dari reservasi berakhir batal')
    a, b, c = st.columns(3)
    a.metric('Reservasi', f'{len(data):,}')
    b.metric('Harga rata-rata per malam', f'{data.avg_price_per_room.mean():,.0f}')
    c.metric('Nilai pesanan yang batal', f'{(data.nilai * data.batal).sum():,.0f}')
    t = data.assign(tgl=pd.to_datetime(dict(year=data.arrival_year, month=data.arrival_month, day=1)))
    t = t.groupby(['tgl', 'status']).size().reset_index(name='jumlah')
    show(px.bar(t, x='tgl', y='jumlah', color='status', color_discrete_map=STATUS,
                labels={'tgl': '', 'jumlah': 'Reservasi'}), 'Kedatangan per bulan')

with pola:
    data['jarak'] = pd.cut(data.lead_time, [-1, 30, 90, 180, 365, 999],
                           labels=['0-30 hari', '31-90 hari', '91-180 hari', '181-365 hari', '> 1 tahun'])
    a, b = st.columns(2)
    with a:
        rate(data, 'jarak', 'Makin jauh hari pesannya?', 'pesan', urut=False)
        rate(data, 'no_of_special_requests', 'Jumlah permintaan khusus', 'jumlah permintaan', urut=False)
    with b:
        rate(data, 'market_segment_type', 'Dari mana pesannya?', 'segmen')
        rate(data, 'room_type_reserved', 'Tipe kamar', 'kamar')

with tabel:
    a, b, c = st.columns([1, 1, 4])
    per_page = a.selectbox('Baris per halaman', [25, 50, 100])
    total = -(-len(data) // per_page)
    hal = b.number_input(f'Halaman (dari {total})', 1, total)
    mentah = data[df.columns]
    st.dataframe(mentah.iloc[(hal - 1) * per_page:hal * per_page], hide_index=True)
    st.download_button('Unduh data tersaring (CSV)', mentah.to_csv(index=False), 'reservasi.csv')
    with st.expander('Statistik deskriptif'):
        st.dataframe(mentah.describe().T.round(2))

with model_tab:
    st.write('Diuji pada 20% data yang tidak dipakai melatih model. **Recall** = dari semua yang benar-benar batal, '
             'berapa yang berhasil ketahuan.')
    st.dataframe(hasil.set_index('Model').style.format('{:.1%}').highlight_max(color='#F1E3B5'))
    m = st.selectbox('Lihat tebakan benar dan salah untuk', list(models))
    show(px.imshow(cm[m], text_auto=True, x=['Jadi datang', 'Batal'], y=['Jadi datang', 'Batal'],
                   labels={'x': 'Tebakan model', 'y': 'Kenyataan'}, color_continuous_scale=['#FFFFFF', BURGUNDY]), m)


def saran(p, batas):
    if p >= max(batas, 0.7):
        return 'Telepon tamunya untuk konfirmasi ulang.'
    if p >= batas:
        return 'Kirim pengingat beberapa hari sebelum kedatangan.'
    return 'Aman, tidak perlu tindakan khusus.'


with cek:
    a, b = st.columns([2, 1])
    pilih = a.multiselect('Model yang dipakai', list(models), default=['Random Forest + SMOTE'])
    batas = b.slider('Dianggap batal kalau peluangnya minimal', 0.1, 0.9, 0.5, 0.05)
    cara = st.radio('Cara input', ['Satu reservasi', 'Banyak sekaligus (CSV)'], horizontal=True)

    if not pilih:
        st.info('Pilih minimal satu model dulu.')

    elif cara == 'Satu reservasi':
        with st.form('baru'):
            k1, k2, k3 = st.columns(3)
            k1.markdown('**Kapan**')
            tgl = k1.date_input('Tanggal datang', pd.Timestamp('2018-06-15'),
                                pd.Timestamp('2017-07-01'), pd.Timestamp('2018-12-31'))
            lead = k1.number_input('Dipesan berapa hari sebelumnya', 0, 500, 60)
            k2.markdown('**Menginap**')
            kerja = k2.number_input('Malam hari kerja', 0, 20, 2)
            akhir = k2.number_input('Malam akhir pekan', 0, 10, 1)
            kamar = k2.selectbox('Tipe kamar', sorted(df.room_type_reserved.unique()))
            k3.markdown('**Pemesanan**')
            asal = k3.selectbox('Asal pemesanan', sorted(df.market_segment_type.unique()))
            harga = k3.number_input('Harga per malam', 0.0, 600.0, 100.0)
            minta = k3.number_input('Permintaan khusus', 0, 5, 0)
            parkir = k3.checkbox('Butuh tempat parkir')
            kirim = st.form_submit_button('Cek risikonya', type='primary')

        if kirim:
            isi = dict(zip(FITUR, [akhir, kerja, int(parkir), kamar, lead, tgl.year, tgl.month, tgl.day,
                                   asal, harga, minta]))
            for kol, n in zip(st.columns(len(pilih)), pilih):
                p = models[n].predict_proba(pd.DataFrame([isi]))[0, 1]
                kol.metric(n, f'{p:.0%}', 'kemungkinan batal', delta_color='off')
                (kol.warning if p >= batas else kol.success)(saran(p, batas))
                ss = st.session_state
                ss.riwayat = ss.get('riwayat', []) + [{'model': n, 'peluang_batal': round(p, 3), **isi}]

        if st.session_state.get('riwayat'):
            h = pd.DataFrame(st.session_state.riwayat)
            with st.expander(f'Riwayat pengecekan ({len(h)})'):
                st.dataframe(h, hide_index=True)
                st.download_button('Unduh riwayat', h.to_csv(index=False), 'riwayat.csv')

    else:
        st.download_button('Unduh contoh format', df[FITUR].head(3).to_csv(index=False), 'contoh.csv')
        file = st.file_uploader('Unggah reservasi baru', type='csv')
        if file:
            baru = pd.read_csv(file)
            if not set(FITUR) <= set(baru.columns) or baru[FITUR].isna().any().any():
                st.error('Kolomnya belum lengkap atau ada sel kosong. Samakan dengan contoh format.')
            else:
                for n in pilih:
                    baru[f'peluang batal ({n})'] = models[n].predict_proba(baru[FITUR])[:, 1].round(3)
                st.dataframe(baru, hide_index=True)
                st.download_button('Unduh hasil', baru.to_csv(index=False), 'hasil.csv')
