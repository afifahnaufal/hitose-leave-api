from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib

app = FastAPI(
    title="PT Chitose HRIS - Leave Prediction & Recommendation API",
    version="1.0.0"
)

# Izinkan akses dari aplikasi web HRIS PHP lokal
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load artefak model saat server menyala
scaler_km = joblib.load("scaler_kmeans.joblib")
kmeans = joblib.load("model_kmeans.joblib")
label_map = joblib.load("label_map_kmeans.joblib")
lgbm_model = joblib.load("model_lgbm_cuti.joblib")
fitur_lgbm = joblib.load("fitur_lgbm.joblib")
kapasitas_bagian = joblib.load("kapasitas_bagian.joblib")

panel = pd.read_csv("panel_cuti_harian.csv")
panel["tanggal_dt"] = pd.to_datetime(panel["tanggal_dt"])


class LeaveRequest(BaseModel):
    recid_bag: int
    tanggal_pilihan: str       # Format: "YYYY-MM-DD"
    lead_time_hari: int        # Selisih hari (tanggal_cuti - tanggal_pengajuan)
    is_ket_mendadak: int = 0   # 1 jika ada keterangan darurat, 0 jika tidak
    is_dekat_libur: int = 0    # 1 jika dekat libur/hari kejepit, 0 jika tidak


@app.get("/")
def health_check():
    return {"status": "online", "service": "HRIS Leave Recommendation API"}


@app.post("/api/v1/rekomendasi-cuti")
def prediksi_dan_rekomendasi(req: LeaveRequest):
    try:
        tgl_target = pd.to_datetime(req.tanggal_pilihan)
    except Exception:
        raise HTTPException(status_code=400, detail="Format tanggal harus YYYY-MM-DD")

    # 1. Klasifikasi Urgensi (K-Means)
    is_mendadak_h0 = 1 if (req.lead_time_hari <= 0 or req.is_ket_mendadak == 1) else 0
    X_u = pd.DataFrame(
        [[req.lead_time_hari, is_mendadak_h0, req.is_dekat_libur]],
        columns=["lead_time_clean", "is_mendadak_h0", "is_dekat_libur"]
    )
    cluster_id = int(kmeans.predict(scaler_km.transform(X_u))[0])
    urgensi = label_map[cluster_id]

    # 2. Prediksi Jumlah Cuti (LightGBM)
    baris_tgl = panel[
        (panel["recid_bag"] == req.recid_bag) & (panel["tanggal_dt"] == tgl_target)
    ]
    if baris_tgl.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Data kalender/panel untuk bagian {req.recid_bag} pada {req.tanggal_pilihan} tidak tersedia."
        )

    pred_cuti = float(np.clip(lgbm_model.predict(baris_tgl[fitur_lgbm])[0], 0, None))
    batas_aman = int(kapasitas_bagian.get(req.recid_bag, 2))
    sisa_kapasitas = batas_aman - pred_cuti

    if sisa_kapasitas >= 1.0:
        status_tanggal = "Aman"
    elif sisa_kapasitas > 0:
        status_tanggal = "Perlu Perhatian"
    else:
        status_tanggal = "Tidak Aman"

    # 3. Cari Tanggal Alternatif (H-7 s.d. H+7) jika Tidak Aman/Perlu Perhatian & Tidak Urgent
    alternatif = []
    if status_tanggal != "Aman" and urgensi == "Tidak Urgent":
        kandidat = panel[
            (panel["recid_bag"] == req.recid_bag) &
            (panel["tanggal_dt"] >= tgl_target - pd.Timedelta(days=7)) &
            (panel["tanggal_dt"] <= tgl_target + pd.Timedelta(days=7)) &
            (panel["tanggal_dt"] != tgl_target)
        ].copy()

        if not kandidat.empty:
            kandidat["pred_cuti"] = np.clip(lgbm_model.predict(kandidat[fitur_lgbm]), 0, None)
            kandidat["sisa_kapasitas"] = batas_aman - kandidat["pred_cuti"]
            kandidat["jarak_hari"] = (kandidat["tanggal_dt"] - tgl_target).abs().dt.days

            kandidat_aman = kandidat[kandidat["sisa_kapasitas"] >= 1.0].sort_values(
                by=["jarak_hari", "sisa_kapasitas"], ascending=[True, False]
            )

            for _, row in kandidat_aman.head(3).iterrows():
                alternatif.append({
                    "tanggal_alternatif": str(row["tanggal_dt"].date()),
                    "selisih_hari": int((row["tanggal_dt"] - tgl_target).days),
                    "prediksi_cuti": round(float(row["pred_cuti"]), 2),
                    "sisa_kapasitas": round(float(row["sisa_kapasitas"]), 2)
                })

    # 4. Susun pesan respons untuk tampilan UI HRIS PHP
    if status_tanggal == "Aman":
        pesan = f"Jadwal Aman. Prediksi cuti bagian {req.recid_bag} sebanyak {pred_cuti:.2f} orang (batas aman: {batas_aman} orang)."
    elif urgensi == "Urgent":
        pesan = f"Tanggal {status_tanggal} (prediksi {pred_cuti:.2f} vs batas {batas_aman}), namun pengajuan terdeteksi URGENT sehingga diteruskan untuk peninjauan khusus HR/Atasan."
    else:
        pesan = f"Tanggal {status_tanggal} (prediksi {pred_cuti:.2f} vs batas {batas_aman}) dan pengajuan bersifat Tidak Urgent. Disarankan memilih tanggal alternatif aman."

    return {
        "recid_bag": req.recid_bag,
        "tanggal_pilihan": str(tgl_target.date()),
        "kategori_urgensi": urgensi,
        "prediksi_jumlah_cuti": round(pred_cuti, 2),
        "batas_aman_bagian": batas_aman,
        "status_keamanan": status_tanggal,
        "pesan_rekomendasi": pesan,
        "saran_tanggal_alternatif": alternatif
    }