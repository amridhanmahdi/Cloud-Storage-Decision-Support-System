import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# KONFIGURASI
# ============================================================
st.set_page_config(
    page_title="DSS Cloud Storage | AHP–TOPSIS",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent
DATA = ROOT / "data"

CRITERIA = [
    "CPU cores",
    "Repository / storage",
    "Operating system",
    "Mobile access",
    "Synchronization",
    "Sharing",
    "Free storage",
    "Trial period",
]
COLS = [
    "cpu_cores_value",
    "repository_gb_value",
    "os_compatibility_score",
    "mobile_access_score",
    "synchronization_score",
    "sharing_score",
    "free_storage_gb_value",
    "trial_days_value",
]
DISPLAY_NAMES = {
    "cpu_cores_value": "CPU cores",
    "repository_gb_value": "Repository (GB)",
    "os_compatibility_score": "OS compatibility",
    "mobile_access_score": "Mobile access",
    "synchronization_score": "Synchronization",
    "sharing_score": "Sharing",
    "free_storage_gb_value": "Free storage (GB)",
    "trial_days_value": "Trial (days)",
}
SAATY = {
    "1/9": 1/9, "1/8": 1/8, "1/7": 1/7, "1/6": 1/6,
    "1/5": 1/5, "1/4": 1/4, "1/3": 1/3, "1/2": 1/2,
    "1": 1.0,
    "2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0,
    "6": 6.0, "7": 7.0, "8": 8.0, "9": 9.0,
}
SAATY_OPTIONS = list(SAATY.keys())
RI = {1:0, 2:0, 3:0.58, 4:0.90, 5:1.12, 6:1.24, 7:1.32, 8:1.41, 9:1.45, 10:1.49}
PAPER_WEIGHTS = np.array([33.0, 27.3, 14.7, 8.7, 5.0, 6.2, 2.8, 2.2], dtype=float)
PAPER_WEIGHTS /= PAPER_WEIGHTS.sum()

# ============================================================
# DATA DAN FUNGSI METODE
# ============================================================
@st.cache_data
def load_data():
    alternatives = pd.read_csv(DATA / "08_topsis_decision_matrix_preprocessed.csv")
    raw = pd.read_csv(DATA / "01_raw_providers_verified.csv")
    weights = pd.read_csv(DATA / "02_ahp_weights_verified.csv")
    return alternatives, raw, weights

def load_experiment_scenarios():
    """Muat sembilan kombinasi eksperimen AHP."""
    path = DATA / "10_kombinasi_AHP_eksperimen_variasi.csv"
    return pd.read_csv(path)

def matrix_from_scenario(row):
    """Bangun matriks dari nama kolom CSV skenario eksperimen."""
    scenario_criteria = [
        "CPU", "Repository", "Operating System", "Mobile Access",
        "Synchronization", "Sharing", "Free Storage", "Trial Period",
    ]
    values = {}
    for i in range(len(CRITERIA)):
        for j in range(i + 1, len(CRITERIA)):
            pair_label = f"{scenario_criteria[i]} vs {scenario_criteria[j]}"
            values[(i, j)] = str(row[pair_label])
    return build_pairwise_matrix(values)

def load_paper_matrix():
    """Muat matriks perbandingan referensi paper untuk pemeriksaan CR."""
    frame = pd.read_csv(DATA / "03_ahp_pairwise_matrix_table7_corrected.csv", index_col=0)
    return frame.to_numpy(dtype=float)

def calculate_ahp(matrix):
    n = matrix.shape[0]
    # Geometric mean / row geometric mean method
    gm = np.prod(matrix, axis=1) ** (1 / n)
    w = gm / gm.sum()
    Aw = matrix @ w
    lambda_max = float(np.mean(Aw / w))
    ci = (lambda_max - n) / (n - 1)
    cr = ci / RI[n] if RI[n] else 0.0
    return w, lambda_max, ci, cr

def calculate_topsis(data, weights):
    """Hitung seluruh tahapan TOPSIS dan kembalikan tabel audit per tahap."""
    X = data[COLS].to_numpy(dtype=float)

    # 1. Matriks keputusan (X)
    decision = pd.DataFrame(X, columns=CRITERIA)
    decision.insert(0, "Provider", data["provider"].values)

    # 2. Normalisasi vektor: r_ij = x_ij / sqrt(sum_i x_ij^2)
    denom = np.sqrt((X ** 2).sum(axis=0))
    R = X / np.where(denom == 0, 1, denom)
    normalized = pd.DataFrame(R, columns=CRITERIA)
    normalized.insert(0, "Provider", data["provider"].values)

    # 3. Matriks ternormalisasi terbobot: v_ij = w_j * r_ij
    V = R * weights
    weighted = pd.DataFrame(V, columns=CRITERIA)
    weighted.insert(0, "Provider", data["provider"].values)

    # Seluruh kriteria diperlakukan sebagai benefit sesuai asumsi model proyek.
    positive = V.max(axis=0)
    negative = V.min(axis=0)

    # 4. Solusi ideal positif dan negatif
    ideals = pd.DataFrame({
        "Kriteria": CRITERIA,
        "Bobot AHP": weights,
        "A+": positive,
        "A-": negative,
    })

    # 5. Jarak terhadap solusi ideal positif dan negatif
    d_positive = np.sqrt(((V - positive) ** 2).sum(axis=1))
    d_negative = np.sqrt(((V - negative) ** 2).sum(axis=1))
    total = d_positive + d_negative
    cc = np.divide(d_negative, total, out=np.zeros_like(total), where=total != 0)

    # 6. Nilai preferensi dan ranking akhir
    result = data[["alternative_id", "provider"]].copy()
    result["D+"] = d_positive
    result["D-"] = d_negative
    result["Closeness Coefficient"] = cc
    result["Peringkat"] = result["Closeness Coefficient"].rank(
        ascending=False, method="min"
    ).astype(int)
    result = result.sort_values(["Peringkat", "provider"]).reset_index(drop=True)

    distances = data[["alternative_id", "provider"]].copy()
    distances["D+"] = d_positive
    distances["D-"] = d_negative

    return result, decision, normalized, weighted, ideals, distances

def build_pairwise_matrix(values):
    n = len(CRITERIA)
    matrix = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            value = SAATY[values[(i, j)]]
            matrix[i, j] = value
            matrix[j, i] = 1 / value
    return matrix

alternatives, raw_data, weight_data = load_data()

# ============================================================
# SESSION STATE
# ============================================================
if "pair_values" not in st.session_state:
    st.session_state.pair_values = {(i, j): "1" for i in range(8) for j in range(i+1, 8)}
if "ahp_done" not in st.session_state:
    st.session_state.ahp_done = False
if "weights" not in st.session_state:
    st.session_state.weights = None
if "matrix" not in st.session_state:
    st.session_state.matrix = None
if "cr" not in st.session_state:
    st.session_state.cr = None
if "weight_source" not in st.session_state:
    st.session_state.weight_source = None

# ============================================================
# SIDEBAR NAVIGASI
# ============================================================
with st.sidebar:
    st.markdown("## ☁️ Cloud Storage DSS")
    st.caption("Sistem Pendukung Keputusan")
    page = st.radio(
        "Navigasi",
        ["Dashboard", "Data Alternatif", "AHP – Bobot Kriteria", "TOPSIS – Perhitungan", "Hasil Rekomendasi"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Metode")
    st.markdown("**AHP** → Bobot kriteria")
    st.markdown("**TOPSIS** → Ranking alternatif")
    st.divider()
    st.caption("Dataset historis Mateen et al. (2021)")

# ============================================================
# HEADER
# ============================================================
st.markdown(
    """
    <div style="padding: 0.4rem 0 0.8rem 0;">
      <div style="font-size: 0.85rem; color: #64748b; letter-spacing: .08em; text-transform: uppercase;">
        Decision Support System
      </div>
      <h1 style="margin: 0; padding: 0;">Pemilihan Layanan Cloud Storage</h1>
      <div style="color: #64748b; font-size: 1rem;">
        Integrasi Analytical Hierarchy Process dan Technique for Order Preference by Similarity to Ideal Solution
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# PAGE 1: DASHBOARD
# ============================================================
if page == "Dashboard":
    st.subheader("Dashboard")
    c1, c2, c3 = st.columns(3)
    c1.metric("Alternatif", f"{len(alternatives)} provider")
    c2.metric("Kriteria", f"{len(CRITERIA)} kriteria")
    c3.metric("Metode", "AHP + TOPSIS")
    st.markdown("### Tujuan sistem")
    st.write(
        "Membantu pengguna menentukan peringkat provider cloud storage berdasarkan "
        "sejumlah kriteria. AHP digunakan untuk memperoleh bobot kepentingan kriteria, "
        "sedangkan TOPSIS digunakan untuk menentukan urutan alternatif berdasarkan "
        "kedekatannya terhadap solusi ideal."
    )
    st.markdown("### Alur pengambilan keputusan")
    flow = st.columns(5)
    steps = [
        ("01", "Data alternatif", "20 provider"),
        ("02", "Input AHP", "Perbandingan kriteria"),
        ("03", "Validasi", "CI dan CR"),
        ("04", "TOPSIS", "Hitung preferensi"),
        ("05", "Rekomendasi", "Ranking provider"),
    ]
    for col, (num, title, desc) in zip(flow, steps):
        with col:
            st.markdown(f"**{num}**")
            st.markdown(f"**{title}**")
            st.caption(desc)
    st.info(
        "Mulai dari halaman Data Alternatif, kemudian buka AHP – Bobot Kriteria. "
        "Setelah CR memenuhi ambang < 0,10, jalankan TOPSIS dan lihat hasil rekomendasi."
    )
    st.markdown("### Informasi metodologi")
    st.write(
        "Dataset merupakan snapshot historis tahun 2021. Paper sumber menerapkan AHP; "
        "TOPSIS merupakan pengembangan pada proyek tugas ini."
    )

# ============================================================
# PAGE 2: ALTERNATIVES
# ============================================================
elif page == "Data Alternatif":
    st.subheader("Data Alternatif")
    st.write("Berikut 20 provider dan nilai kriteria setelah preprocessing.")
    shown = alternatives[["alternative_id", "provider"] + COLS].rename(
        columns={"alternative_id": "ID", "provider": "Provider", **DISPLAY_NAMES}
    )
    st.dataframe(shown, use_container_width=True, hide_index=True)
    with st.expander("Lihat atribut asli dari paper"):
        st.dataframe(raw_data, use_container_width=True, hide_index=True)
    st.caption(
        "Aturan preprocessing: batas atas rentang CPU/repository; 1 TB = 1000 GB; "
        "Unlimited repository dibatasi 250.000 GB; Ya/Tidak dikonversi menjadi 1/0."
    )

# ============================================================
# PAGE 3: AHP
# ============================================================
elif page == "AHP – Bobot Kriteria":
    st.subheader("AHP – Perbandingan Berpasangan")
    st.write(
        "Pilih salah satu dari 10 sumber bobot. Sembilan sumber merupakan kombinasi eksperimen "
        "AHP, sedangkan satu sumber menggunakan bobot referensi Mateen et al. (2021). "
        "Bobot untuk setiap kombinasi dihitung dari matriks perbandingan AHP-nya."
    )
    scenarios = load_experiment_scenarios()
    scenario_labels = {
        "01_CPU_dominan": "01 · CPU dominan",
        "02_Repository_dominan": "02 · Repository dominan",
        "03_OS_dominan": "03 · Operating System dominan",
        "04_Mobile_dominan": "04 · Mobile Access dominan",
        "05_Synchronization_dominan": "05 · Synchronization dominan",
        "06_Sharing_dominan": "06 · Sharing dominan",
        "07_FreeStorage_dominan": "07 · Free Storage dominan",
        "08_TrialPeriod_dominan": "08 · Trial Period dominan",
        "10_Kontradiksi_tidak_konsisten": "09 · Preferensi kontradiktif",
    }
    source_options = [scenario_labels[x] for x in scenarios["Scenario"].tolist()]
    source_options.append("10 · Bobot referensi paper (Mateen et al., 2021)")
    selected_source = st.radio(
        "Sumber bobot",
        source_options,
        key="ahp_source_choice",
        horizontal=False,
    )

    selected_scenario_name = next(
        (name for name, label in scenario_labels.items() if label == selected_source),
        None,
    )
    if selected_scenario_name:
        row = scenarios.loc[scenarios["Scenario"] == selected_scenario_name].iloc[0]
        matrix = matrix_from_scenario(row)
        weights, lam, ci, cr = calculate_ahp(matrix)
        source_name = selected_source
    else:
        matrix = load_paper_matrix()
        weights = PAPER_WEIGHTS.copy()
        lam, ci, cr = calculate_ahp(matrix)[1:]
        source_name = "Bobot referensi paper (Mateen et al., 2021)"

    st.session_state.weights = weights
    st.session_state.matrix = matrix
    st.session_state.cr = cr
    st.session_state.ahp_done = True
    st.session_state.weight_source = source_name
    for result_key in ("topsis_result", "normalized", "weighted", "ideals"):
        st.session_state.pop(result_key, None)

    st.divider()
    st.markdown("#### Bobot kriteria dari sumber terpilih")
    metric_cols = st.columns(2)
    metric_cols[0].metric("Consistency Ratio (CR)", f"{cr:.4f}")
    metric_cols[1].metric("Status konsistensi", "Konsisten" if cr < 0.10 else "Tidak konsisten")
    if cr < 0.10:
        st.success("Matriks memenuhi ambang CR < 0,10. Bobot dapat digunakan untuk TOPSIS.")
    else:
        st.error("Matriks tidak memenuhi ambang CR < 0,10. TOPSIS akan dikunci untuk sumber bobot ini.")

    weights_table = pd.DataFrame({
        "Kriteria": CRITERIA,
        "Bobot": weights,
        "Bobot (%)": weights * 100,
    }).sort_values("Bobot", ascending=False).reset_index(drop=True)
    st.dataframe(
        weights_table.style.format({"Bobot": "{:.4f}", "Bobot (%)": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("#### Visualisasi bobot")
    chart_data = weights_table.set_index("Kriteria")[["Bobot (%)"]]
    st.bar_chart(chart_data, horizontal=True)
    with st.expander("Lihat matriks perbandingan berpasangan"):
        st.dataframe(
            pd.DataFrame(matrix, index=CRITERIA, columns=CRITERIA).round(4),
            use_container_width=True,
        )
    if selected_scenario_name:
        st.caption(
            "Skenario ini merupakan input simulasi untuk eksperimen preferensi, bukan "
            "preferensi aktual pengguna atau bobot yang dilaporkan dalam paper."
        )
    else:
        st.caption(
            "Bobot diambil dari hasil AHP yang dilaporkan pada paper. CR diperiksa menggunakan "
            "matriks perbandingan berpasangan Table 7 yang telah dikoreksi."
        )

# ============================================================
# PAGE 4: TOPSIS
# ============================================================
elif page == "TOPSIS – Perhitungan":
    st.subheader("TOPSIS – Perhitungan")
    st.write(
        "Halaman ini memperlihatkan enam tahapan perhitungan TOPSIS secara transparan, "
        "mulai dari matriks keputusan sampai ranking akhir."
    )
    if not st.session_state.ahp_done or st.session_state.weights is None:
        st.warning("Bobot AHP belum tersedia. Selesaikan pemilihan sumber bobot terlebih dahulu.")
    elif st.session_state.cr is None or st.session_state.cr >= 0.10:
        st.error("TOPSIS dikunci karena CR tidak memenuhi syarat < 0,10. Kembali ke halaman AHP.")
    else:
        st.success(
            f"Bobot siap digunakan. Sumber: {st.session_state.weight_source} "
            f"| CR = {st.session_state.cr:.4f}"
        )
        with st.expander("Bobot AHP yang digunakan", expanded=True):
            weight_view = pd.DataFrame({"Kriteria": CRITERIA, "Bobot": st.session_state.weights})
            weight_view["Bobot (%)"] = weight_view["Bobot"] * 100
            st.dataframe(
                weight_view.style.format({"Bobot": "{:.5f}", "Bobot (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True,
            )

        if st.button("Jalankan perhitungan TOPSIS", type="primary"):
            (result, decision, normalized, weighted,
             ideals, distances) = calculate_topsis(alternatives, st.session_state.weights)
            st.session_state.topsis_result = result
            st.session_state.decision = decision
            st.session_state.normalized = normalized
            st.session_state.weighted = weighted
            st.session_state.ideals = ideals
            st.session_state.distances = distances
            st.success("Seluruh tahapan perhitungan TOPSIS selesai.")

        if "topsis_result" in st.session_state:
            st.markdown("### Transparansi enam tahapan TOPSIS")

            with st.expander("1. Matriks keputusan (X)", expanded=True):
                st.caption(
                    "Berisi nilai awal setiap alternatif untuk delapan kriteria setelah preprocessing. "
                    "Satuan mengikuti masing-masing kriteria: CPU cores, GB, skor kompatibilitas, "
                    "indikator fitur, dan hari trial."
                )
                st.dataframe(
                    st.session_state.decision.style.format({c: "{:.4f}" for c in CRITERIA}),
                    use_container_width=True, hide_index=True
                )

            with st.expander("2. Matriks ternormalisasi (R)"):
                st.caption(
                    "Normalisasi vektor: rᵢⱼ = xᵢⱼ / √(Σᵢ xᵢⱼ²). "
                    "Normalisasi membuat nilai antarkriteria berada pada skala yang dapat dibandingkan."
                )
                st.dataframe(
                    st.session_state.normalized.style.format({c: "{:.6f}" for c in CRITERIA}),
                    use_container_width=True, hide_index=True
                )

            with st.expander("3. Matriks ternormalisasi terbobot (V)"):
                st.caption(
                    "Setiap nilai R dikalikan bobot AHP kriterianya: vᵢⱼ = wⱼ × rᵢⱼ."
                )
                st.dataframe(
                    st.session_state.weighted.style.format({c: "{:.6f}" for c in CRITERIA}),
                    use_container_width=True, hide_index=True
                )

            with st.expander("4. Solusi ideal positif (A+) dan negatif (A−)"):
                st.caption(
                    "Dalam konfigurasi proyek saat ini seluruh delapan kriteria diperlakukan sebagai benefit. "
                    "Karena itu A+ adalah nilai maksimum dan A− adalah nilai minimum pada setiap kolom V."
                )
                st.dataframe(
                    st.session_state.ideals.style.format(
                        {"Bobot AHP": "{:.5f}", "A+": "{:.6f}", "A-": "{:.6f}"}
                    ),
                    use_container_width=True, hide_index=True
                )

            with st.expander("5. Jarak alternatif terhadap solusi ideal"):
                st.caption(
                    "D+ = √Σ(vᵢⱼ − A+ⱼ)² dan D− = √Σ(vᵢⱼ − A−ⱼ)². "
                    "Alternatif yang baik cenderung memiliki D+ kecil dan D− besar."
                )
                st.dataframe(
                    st.session_state.distances.style.format({"D+": "{:.6f}", "D-": "{:.6f}"}),
                    use_container_width=True, hide_index=True
                )

            with st.expander("6. Nilai preferensi dan ranking akhir", expanded=True):
                st.caption(
                    "Closeness Coefficient = D− / (D+ + D−). "
                    "Nilai lebih besar menunjukkan alternatif lebih dekat ke solusi ideal positif "
                    "dan lebih jauh dari solusi ideal negatif."
                )
                st.dataframe(
                    st.session_state.topsis_result.style.format({
                        "D+": "{:.6f}",
                        "D-": "{:.6f}",
                        "Closeness Coefficient": "{:.6f}",
                    }),
                    use_container_width=True, hide_index=True
                )
                st.bar_chart(
                    st.session_state.topsis_result.sort_values(
                        "Closeness Coefficient", ascending=True
                    ).set_index("provider")["Closeness Coefficient"]
                )
                csv = st.session_state.topsis_result.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "Unduh ranking TOPSIS (CSV)",
                    data=csv,
                    file_name="hasil_ranking_ahp_topsis.csv",
                    mime="text/csv",
                )

# ============================================================
# PAGE 5: RESULTS
# ============================================================
elif page == "Hasil Rekomendasi":
    st.subheader("Hasil Rekomendasi")
    if "topsis_result" not in st.session_state:
        st.warning("Hasil belum tersedia. Jalankan TOPSIS terlebih dahulu.")
    else:
        result = st.session_state.topsis_result
        best = result.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Peringkat pertama", best["provider"])
        c2.metric("Closeness Coefficient", f"{best['Closeness Coefficient']:.4f}")
        c3.metric("Jumlah alternatif", str(len(result)))
        st.markdown("#### Ranking seluruh provider")
        st.dataframe(
            result.style.format({
                "D+": "{:.5f}",
                "D-": "{:.5f}",
                "Closeness Coefficient": "{:.5f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        chart_data = result.sort_values("Closeness Coefficient", ascending=True).set_index("provider")
        st.markdown("#### Visualisasi nilai preferensi")
        st.bar_chart(chart_data["Closeness Coefficient"])
        csv = result.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Unduh hasil ranking (CSV)",
            data=csv,
            file_name="hasil_ranking_ahp_topsis.csv",
            mime="text/csv",
            type="primary",
        )
        st.caption(
            "Peringkat tertinggi adalah alternatif dengan Closeness Coefficient terbesar. "
            "Interpretasi tetap dibatasi oleh asumsi preprocessing dan karakteristik dataset historis."
        )

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "DSS AHP–TOPSIS | Dataset: Mateen et al. (2021) | "
    "AHP untuk pembobotan kriteria, TOPSIS untuk pemeringkatan alternatif."
)
