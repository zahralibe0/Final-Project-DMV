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
