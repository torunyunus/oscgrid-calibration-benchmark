"""OscGrid protokol v2.2 etiketli pencere veri seti üretici.

Kullanım:
    python build_labeled_v22.py --csv labeled.csv --splits ../03_protokol_v2/v2.1/splits_v2.csv --out labeled_v22.npz

Kurallar (protocol_v2.2.json ile aynı):
  * Görünüm (file_name) başına, 'sample' ardışık ve 8 kanaldan en az biri mevcut olan kesintisiz bölütler.
  * Pencere 256 örnek (1600 Hz'de 8 periyot), adım 64 örnek.
  * Mevcut kanalların tamamı pencere boyunca sabitse (ölü pencere) pencere atılır.
  * Kanal maskesi: kanal pencerenin 256 örneğinin hepsinde sonluysa 1; aksi halde 0 ve değerler 0.
  * Hedef: ML1/ML2/ML3 grubu (ML_k* sütunlarından herhangi biri 1) pencerenin SON örneğinde (nedensel).
  * 0cc309ad (02d6ce04'ün bit düzeyinde etiketsiz kopyası) çıkarılır.
  * Ölçek: sekonder birim; I ve U ölçekleri yalnız dev-train (dev_fold 1-4) pencerelerinden, maskeli
    değerlerin RMS'i olarak hesaplanır. Pencere başına normalizasyon yok.
Girdi kanalları ve etiketler ayrı tutulur; ML sütunları hiçbir zaman X'e girmez.
"""
import argparse, hashlib, json
import numpy as np, pandas as pd

CH8 = ['IA', 'IC', 'UA BB', 'UB BB', 'UC BB', 'UA CL', 'UB CL', 'UC CL']
CORE5 = [0, 1, 2, 3, 4]
IS_I = np.array([1, 1, 0, 0, 0, 0, 0, 0], bool)
WIN, STRIDE = 256, 64
DROP = {'0cc309ad864622e119b95983e707343f'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True); ap.add_argument('--splits', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    ml_cols = {k: [c for c in d.columns if c == f'ML_{k}' or c.startswith(f'ML_{k}_')] for k in (1, 2, 3)}
    d['rid'] = d.file_name.str.split('_').str[0]
    d = d[~d.rid.isin(DROP)]
    s = pd.read_csv(a.splits).set_index('record_id')
    missing = set(d.rid) - set(s.index)
    assert not missing, f'splits dosyasında olmayan kayıt: {list(missing)[:3]}'

    X, M, Y, YA, meta = [], [], [], [], []
    for view, g in d.groupby('file_name', sort=True):
        g = g.sort_values('sample').drop_duplicates('sample')
        v = g[CH8].to_numpy(np.float32); fin = np.isfinite(v)
        lab = np.stack([(g[ml_cols[k]].fillna(0).to_numpy() > 0).any(1) for k in (1, 2, 3)], 1)
        smp = g['sample'].to_numpy()
        good = fin.any(1)
        seg = np.cumsum((~good) | np.r_[True, np.diff(smp) != 1])
        rid = g.rid.iloc[0]
        for sid in np.unique(seg[good]):
            ix = np.where(seg == sid)[0]
            for st in range(0, len(ix) - WIN + 1, STRIDE):
                j = ix[st:st + WIN]
                w = v[j]; f = fin[j]
                m = f.all(0)
                sd = np.nanstd(np.where(f, w, np.nan), 0) if f.any() else np.zeros(8)
                if np.all(np.nan_to_num(sd[f.any(0)], nan=0.0) < 1e-9):
                    continue  # ölü pencere
                w = np.where(m[None, :], np.nan_to_num(w), 0.0).astype(np.float32)
                X.append(w.T); M.append(m); Y.append(lab[j[-1]]); YA.append(lab[j].any(0))
                meta.append((rid, view, int(smp[j[0]]), int(smp[j[-1]])))
    X = np.stack(X); M = np.stack(M); Y = np.stack(Y).astype(np.uint8); YA = np.stack(YA).astype(np.uint8)
    md = pd.DataFrame(meta, columns=['record_id', 'file_name', 'start_sample', 'end_sample'])
    md['partition'] = s.partition.reindex(md.record_id).values
    md['dev_fold'] = s.dev_fold.reindex(md.record_id).fillna(-1).astype(int).values
    md['event_group'] = s.event_group.reindex(md.record_id).values
    md['calib'] = s.calib.reindex(md.record_id).values

    tr = (md.partition == 'dev').values & (md.dev_fold >= 1).values
    def rms(chmask):
        vals = X[tr][:, chmask, :]; mm = M[tr][:, chmask]
        return float(np.sqrt((vals[mm] ** 2).mean()))
    scale_I, scale_U = rms(IS_I), rms(~IS_I)
    scale = np.where(IS_I, scale_I, scale_U).astype(np.float32)

    np.savez_compressed(a.out, X_secondary=X, mask=M, y_end=Y, y_any=YA,
                        core5_complete=M[:, CORE5].all(1),
                        record_id=np.asarray(md.record_id.to_numpy(dtype=str), dtype='U32'), file_name=np.asarray(md.file_name.to_numpy(dtype=str), dtype='U80'),
                        start_sample=md.start_sample.values, end_sample=md.end_sample.values,
                        partition=np.asarray(md.partition.to_numpy(dtype=str), dtype='U8'), dev_fold=md.dev_fold.values,
                        event_group=np.asarray(md.event_group.to_numpy(dtype=str), dtype='U32'), calib=np.asarray(md.calib.to_numpy(dtype=str), dtype='U16'),
                        channels=np.array(CH8), scale=scale, labels=np.array(['ML1', 'ML2', 'ML3']))
    summ = {
        'protocol': '2.2', 'windows': int(len(X)), 'win': WIN, 'stride': STRIDE,
        'records': int(md.record_id.nunique()), 'views': int(md.file_name.nunique()),
        'core5_complete_windows': int(M[:, CORE5].all(1).sum()),
        'cl_available_windows': int(M[:, 5:].all(1).sum()),
        'scale_I_A': round(scale_I, 4), 'scale_U_V': round(scale_U, 4),
        'partition_windows': md.partition.value_counts().to_dict(),
        'partition_records': md.groupby('partition').record_id.nunique().to_dict(),
        'y_end_positive_windows': dict(zip(['ML1', 'ML2', 'ML3'], Y.sum(0).tolist())),
        'channel_availability': dict(zip(CH8, M.mean(0).round(4).tolist())),
    }
    with open(a.out.replace('.npz', '_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summ, fh, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
