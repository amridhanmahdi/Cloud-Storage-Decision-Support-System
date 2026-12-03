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
RI = {1:0, 2:0, 3:0.58, 4:0.90, 5:1.12, 6:1.24, 7:1.32, 8:1.41, 9:1.45, 10:1.49, 11:1.51, 12:1.48, 13:1.56, 14:1.57, 15:1.59}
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
    return build_pairwise_matrix(values, len(CRITERIA))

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

def calculate_topsis(data, weights, criteria_names, criterion_cols, directions):
    X = data[criterion_cols].to_numpy(dtype=float)
    decision = pd.DataFrame(X, columns=criteria_names)
    decision.insert(0, "Provider", data["provider"].values)
    denom = np.sqrt((X ** 2).sum(axis=0))
    R = X / np.where(denom == 0, 1, denom)
    normalized = pd.DataFrame(R, columns=criteria_names)
    normalized.insert(0, "Provider", data["provider"].values)
    V = R * weights
    weighted = pd.DataFrame(V, columns=criteria_names)
    weighted.insert(0, "Provider", data["provider"].values)
    positive, negative = [], []
    for j, direction in enumerate(directions):
        if direction == "Benefit":
            positive.append(V[:, j].max()); negative.append(V[:, j].min())
        else:
            positive.append(V[:, j].min()); negative.append(V[:, j].max())
    positive, negative = np.array(positive), np.array(negative)
    ideals = pd.DataFrame({"Kriteria": criteria_names, "Arah": directions,
                           "Bobot AHP": weights, "A+": positive, "A-": negative})
    d_positive = np.sqrt(((V - positive) ** 2).sum(axis=1))
    d_negative = np.sqrt(((V - negative) ** 2).sum(axis=1))
    total = d_positive + d_negative
    cc = np.divide(d_negative, total, out=np.zeros_like(total), where=total != 0)
    result = data[["alternative_id", "provider"]].copy()
    result["D+"] = d_positive; result["D-"] = d_negative
    result["Closeness Coefficient"] = cc
    result["Peringkat"] = result["Closeness Coefficient"].rank(ascending=False, method="min").astype(int)
    result = result.sort_values(["Peringkat", "provider"]).reset_index(drop=True)
    distances = data[["alternative_id", "provider"]].copy()
    distances["D+"] = d_positive; distances["D-"] = d_negative
    return result, decision, normalized, weighted, ideals, distances

def build_pairwise_matrix(values, n):
    matrix = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            value = SAATY[values[(i, j)]]
            matrix[i, j] = value; matrix[j, i] = 1 / value
    return matrix

def generate_consistent_pairwise_matrix(n, threshold=0.10, max_attempts=10000, seed=None):
    """Generate Saaty-scale pairwise judgments and accept only CR < threshold.

    Judgments are derived from latent priority ratios, rounded to the nearest
    Saaty scale, then validated using the same AHP consistency calculation.
    """
    rng = np.random.default_rng(seed)
    scale = np.array([SAATY[k] for k in SAATY_OPTIONS], dtype=float)
    for attempt in range(1, max_attempts + 1):
        # Log-normal priorities create a range of possible criterion importance.
        spread = 0.75 if attempt <= max_attempts // 2 else 0.45
        priorities = np.exp(rng.normal(0.0, spread, n))
        matrix = np.ones((n, n), dtype=float)
        for i in range(n):
            for j in range(i + 1, n):
                ratio = priorities[i] / priorities[j]
                value = scale[np.argmin(np.abs(np.log(scale) - np.log(ratio)))]
                matrix[i, j] = value
                matrix[j, i] = 1.0 / value
        weights, lam, ci, cr = calculate_ahp(matrix)
        if cr < threshold:
            return matrix, weights, lam, ci, cr, attempt

    # A fully equal matrix is the guaranteed-valid fallback (CR = 0).
    matrix = np.ones((n, n), dtype=float)
    weights, lam, ci, cr = calculate_ahp(matrix)
    return matrix, weights, lam, ci, cr, max_attempts

alternatives, raw_data, weight_data = load_data()

def _active_data():
    frame = alternatives.copy()
    for item in st.session_state.custom_criteria:
        frame[item["col"]] = st.session_state.custom_values[item["col"]]
    return frame

def _active_criteria_names(): return CRITERIA + [x["name"] for x in st.session_state.custom_criteria]
def _active_criterion_cols(): return COLS + [x["col"] for x in st.session_state.custom_criteria]
def _active_directions(): return ["Benefit"] * len(CRITERIA) + [x["direction"] for x in st.session_state.custom_criteria]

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
if "custom_criteria" not in st.session_state:
    st.session_state.custom_criteria = []
if "custom_values" not in st.session_state:
    st.session_state.custom_values = {}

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
    c2.metric("Kriteria", f"{len(CRITERIA) + len(st.session_state.custom_criteria)} kriteria")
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
    st.subheader("Data Alternatif dan Pengelolaan Kriteria")
    st.write("Kriteria dasar berasal dari dataset. Kriteria tambahan hanya dibuat jika pengguna mengisinya secara manual.")
    with st.expander("+ Tambah kriteria secara manual", expanded=True):
        with st.form("add_custom_criterion"):
            cname = st.text_input("Nama kriteria", placeholder="Contoh: Security")
            cdesc = st.text_input("Deskripsi (opsional)")
            ctype = st.selectbox("Tipe nilai", ["Numerik"])
            direction = st.selectbox("Jenis preferensi", ["Benefit", "Cost"], help="Benefit: semakin besar semakin baik. Cost: semakin kecil semakin baik.")
            submitted = st.form_submit_button("Tambah Kriteria")
            if submitted:
                if not cname.strip(): st.error("Nama kriteria wajib diisi.")
                elif len(CRITERIA) + len(st.session_state.custom_criteria) >= 15: st.error("Maksimal 15 kriteria didukung agar tabel Random Index AHP tetap tersedia.")
                elif cname.strip().lower() in [x["name"].lower() for x in st.session_state.custom_criteria] or cname.strip().lower() in [x.lower() for x in CRITERIA]: st.error("Nama kriteria sudah digunakan.")
                else:
                    key = "custom_" + str(len(st.session_state.custom_criteria)+1)
                    st.session_state.custom_criteria.append({"name": cname.strip(), "description": cdesc, "direction": direction, "col": key})
                    st.session_state.custom_values[key] = [0.0] * len(alternatives)
                    st.session_state.ahp_done = False
                    st.success(f"Kriteria '{cname.strip()}' ditambahkan. Isi nilainya pada tabel di bawah.")
    if st.session_state.custom_criteria:
        st.markdown("#### Kriteria tambahan")
        for idx, item in enumerate(st.session_state.custom_criteria):
            c1, c2, c3 = st.columns([4, 2, 1])
            c1.write(f"**{item['name']}** — {item['description'] or 'Tanpa deskripsi'}")
            c2.caption(item["direction"])
            if c3.button("Hapus", key=f"remove_{item['col']}"):
                st.session_state.custom_criteria.pop(idx); st.session_state.custom_values.pop(item["col"], None)
                st.session_state.ahp_done = False
                st.rerun()
        st.markdown("#### Masukkan nilai kriteria tambahan untuk setiap alternatif")
        value_df = pd.DataFrame({"Provider": alternatives["provider"].tolist()})
        for item in st.session_state.custom_criteria:
            value_df[item["name"]] = st.session_state.custom_values[item["col"]]
        edited = st.data_editor(value_df, use_container_width=True, hide_index=True,
                                disabled=["Provider"], key="custom_values_editor",
                                column_config={item["name"]: st.column_config.NumberColumn(item["name"], min_value=0.0, step=0.1, required=True) for item in st.session_state.custom_criteria})
        if st.button("Simpan nilai kriteria tambahan", type="primary"):
            for item in st.session_state.custom_criteria:
                st.session_state.custom_values[item["col"]] = edited[item["name"]].fillna(0).astype(float).tolist()
            st.session_state.ahp_done = False
            st.success("Nilai kriteria tambahan disimpan.")
    combined = alternatives.copy()
    for item in st.session_state.custom_criteria:
        combined[item["col"]] = st.session_state.custom_values[item["col"]]
    view_cols = ["alternative_id", "provider"] + COLS + [x["col"] for x in st.session_state.custom_criteria]
    display_cols = {"alternative_id":"ID", "provider":"Provider", **DISPLAY_NAMES}
    display_cols.update({x["col"]:x["name"] for x in st.session_state.custom_criteria})
    st.markdown("#### Matriks keputusan")
    st.dataframe(combined[view_cols].rename(columns=display_cols), use_container_width=True, hide_index=True)
    with st.expander("Lihat atribut asli dari paper"):
        st.dataframe(raw_data, use_container_width=True, hide_index=True)
    st.caption("Data dasar tidak diubah. Nilai kriteria custom disimpan dalam sesi aplikasi dan dapat diubah melalui editor tabel.")

# ============================================================
# PAGE 3: AHP
# ============================================================
elif page == "AHP – Bobot Kriteria":
    st.subheader("AHP – Pemilihan Sumber Bobot")
    scenarios = load_experiment_scenarios()
    scenario_labels = {
        "01_CPU_dominan": "CPU dominan", "02_Repository_dominan": "Repository dominan",
        "03_OS_dominan": "Operating System dominan", "04_Mobile_dominan": "Mobile Access dominan",
        "05_Synchronization_dominan": "Synchronization dominan", "06_Sharing_dominan": "Sharing dominan",
        "07_FreeStorage_dominan": "Free Storage dominan", "08_TrialPeriod_dominan": "Trial Period dominan",
    }
    criteria_names = CRITERIA + [x["name"] for x in st.session_state.custom_criteria]
    criterion_cols = COLS + [x["col"] for x in st.session_state.custom_criteria]
    directions = ["Benefit"] * len(CRITERIA) + [x["direction"] for x in st.session_state.custom_criteria]
    custom_mode = bool(st.session_state.custom_criteria)
    if custom_mode:
        st.info("Kriteria custom aktif. Sumber bobot paper dan skenario delapan kriteria tidak diterapkan otomatis.")
        selected_source = st.radio(
            "Metode pengisian perbandingan AHP",
            ["Generate otomatis (CR < 0,10)", "Perbandingan manual pengguna"],
            horizontal=True,
        )
    else:
        source_filter = st.multiselect(
            "Filter sumber bobot",
            ["Eksperimen dominansi", "Bobot referensi paper", "Preferensi seimbang", "Generate otomatis"],
            default=["Eksperimen dominansi", "Bobot referensi paper", "Preferensi seimbang", "Generate otomatis"],
        )
        options = []
        if "Eksperimen dominansi" in source_filter:
            options += [f"Eksperimen · {v}" for v in scenario_labels.values()]
        if "Preferensi seimbang" in source_filter:
            options += ["Preferensi seimbang (semua kriteria setara)"]
        if "Bobot referensi paper" in source_filter:
            options += ["Bobot referensi paper (Mateen et al., 2021)"]
        if "Generate otomatis" in source_filter:
            options += ["Generate otomatis (CR < 0,10)"]
        if not options:
            st.warning("Pilih minimal satu kategori sumber bobot.")
            st.stop()
        selected_source = st.selectbox("Pilih satu sumber bobot", options)

    n = len(criteria_names)
    if selected_source == "Generate otomatis (CR < 0,10)":
        st.write("Sistem akan membentuk matriks perbandingan berpasangan menggunakan skala Saaty, menghitung bobot, lalu memeriksa CR. Matriks hanya diterima jika CR < 0,10.")
        seed_value = st.number_input("Seed (opsional; gunakan angka yang sama untuk hasil yang dapat direproduksi)", min_value=0, max_value=2147483647, value=42, step=1)
        if st.button("Buat perbandingan AHP otomatis", type="primary"):
            matrix, weights, lam, ci, cr, attempts = generate_consistent_pairwise_matrix(n, threshold=0.10, seed=int(seed_value))
            st.session_state.matrix = matrix
            st.session_state.weights = weights
            st.session_state.cr = cr
            st.session_state.ahp_done = True
            st.session_state.weight_source = selected_source
            st.session_state.auto_attempts = attempts
            for result_key in ("topsis_result", "normalized", "weighted", "ideals"):
                st.session_state.pop(result_key, None)
        valid_saved = (
            st.session_state.ahp_done
            and st.session_state.matrix is not None
            and st.session_state.matrix.shape == (n, n)
            and st.session_state.weight_source == selected_source
        )
        if not valid_saved:
            st.info("Klik tombol di atas untuk menghasilkan matriks dan bobot otomatis.")
            st.stop()
        matrix = st.session_state.matrix
        weights = st.session_state.weights
        cr = st.session_state.cr
        lam = float(np.mean((matrix @ weights) / weights))
        ci = (lam - n) / (n - 1) if n > 1 else 0.0
        st.caption(f"Matriks valid ditemukan setelah {st.session_state.get('auto_attempts', 1)} percobaan.")
    elif selected_source == "Perbandingan manual pengguna":
        st.write(f"Masukkan nilai Saaty untuk {n*(n-1)//2} pasangan kriteria. Nilai resiprokal diisi otomatis.")
        pair_values = {}
        with st.form("manual_ahp_form"):
            for i in range(n):
                for j in range(i+1, n):
                    a, b = st.columns([3, 2])
                    a.write(f"**{criteria_names[i]}** dibanding **{criteria_names[j]}**")
                    pair_values[(i,j)] = b.selectbox("Preferensi", SAATY_OPTIONS, index=8, key=f"pair_{i}_{j}", label_visibility="collapsed")
            submitted = st.form_submit_button("Hitung bobot AHP", type="primary")
        if submitted:
            matrix = build_pairwise_matrix(pair_values, n)
            weights, lam, ci, cr = calculate_ahp(matrix)
            st.session_state.weights = weights
            st.session_state.matrix = matrix
            st.session_state.cr = cr
            st.session_state.ahp_done = True
            st.session_state.weight_source = selected_source
            for result_key in ("topsis_result", "normalized", "weighted", "ideals"):
                st.session_state.pop(result_key, None)
        if st.session_state.ahp_done and st.session_state.matrix is not None and st.session_state.matrix.shape == (n, n) and st.session_state.weight_source == selected_source:
            matrix = st.session_state.matrix
            weights = st.session_state.weights
            cr = st.session_state.cr
            lam = float(np.mean((matrix @ weights) / weights))
            ci = (lam - n) / (n - 1) if n > 1 else 0.0
        else:
            st.warning("Isi perbandingan lalu klik Hitung bobot AHP.")
            st.stop()
    elif selected_source == "Preferensi seimbang (semua kriteria setara)":
        matrix = np.ones((len(CRITERIA), len(CRITERIA)))
        weights = np.ones(len(CRITERIA))/len(CRITERIA)
        _, lam, ci, cr = calculate_ahp(matrix)
    elif selected_source.startswith("Eksperimen"):
        selected_label = selected_source.replace("Eksperimen · ", "")
        scenario_name = next(k for k,v in scenario_labels.items() if v == selected_label)
        row = scenarios.loc[scenarios["Scenario"] == scenario_name].iloc[0]
        matrix = matrix_from_scenario(row)
        weights, lam, ci, cr = calculate_ahp(matrix)
    else:
        matrix = load_paper_matrix()
        weights = PAPER_WEIGHTS.copy()
        _, lam, ci, cr = calculate_ahp(matrix)

    st.session_state.weights = weights; st.session_state.matrix = matrix; st.session_state.cr = cr
    st.session_state.ahp_done = True; st.session_state.weight_source = selected_source
    for result_key in ("topsis_result", "normalized", "weighted", "ideals"): st.session_state.pop(result_key, None)
    st.divider()
    m1,m2 = st.columns(2); m1.metric("Consistency Ratio (CR)", f"{cr:.4f}"); m2.metric("Status", "Konsisten" if cr < 0.10 else "Tidak konsisten")
    if cr < 0.10: st.success("Matriks memenuhi CR < 0,10. Bobot dapat digunakan pada TOPSIS.")
    else: st.error("CR ≥ 0,10. Perbaiki perbandingan AHP; TOPSIS dikunci.")
    weights_table = pd.DataFrame({"Kriteria":criteria_names, "Bobot":weights, "Bobot (%)":weights*100}).sort_values("Bobot",ascending=False).reset_index(drop=True)
    st.dataframe(weights_table.style.format({"Bobot":"{:.4f}","Bobot (%)":"{:.2f}%"}), use_container_width=True, hide_index=True)
    st.bar_chart(weights_table.set_index("Kriteria")[["Bobot (%)"]], horizontal=True)
    with st.expander("Matriks perbandingan berpasangan"):
        st.dataframe(pd.DataFrame(matrix,index=criteria_names,columns=criteria_names).round(4),use_container_width=True)
    st.caption("Skenario dominansi dan preferensi seimbang adalah simulasi. Skenario kontradiktif sengaja tidak disediakan; konsistensi tetap dievaluasi menggunakan CR.")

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
            weight_view = pd.DataFrame({"Kriteria": _active_criteria_names(), "Bobot": st.session_state.weights})
            weight_view["Bobot (%)"] = weight_view["Bobot"] * 100
            st.dataframe(
                weight_view.style.format({"Bobot": "{:.5f}", "Bobot (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True,
            )

        if st.button("Jalankan perhitungan TOPSIS", type="primary"):
            (result, decision, normalized, weighted,
             ideals, distances) = calculate_topsis(_active_data(), st.session_state.weights, _active_criteria_names(), _active_criterion_cols(), _active_directions())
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
                    st.session_state.decision.style.format({c: "{:.4f}" for c in _active_criteria_names()}),
                    use_container_width=True, hide_index=True
                )

            with st.expander("2. Matriks ternormalisasi (R)"):
                st.caption(
                    "Normalisasi vektor: rᵢⱼ = xᵢⱼ / √(Σᵢ xᵢⱼ²). "
                    "Normalisasi membuat nilai antarkriteria berada pada skala yang dapat dibandingkan."
                )
                st.dataframe(
                    st.session_state.normalized.style.format({c: "{:.6f}" for c in _active_criteria_names()}),
                    use_container_width=True, hide_index=True
                )

            with st.expander("3. Matriks ternormalisasi terbobot (V)"):
                st.caption(
                    "Setiap nilai R dikalikan bobot AHP kriterianya: vᵢⱼ = wⱼ × rᵢⱼ."
                )
                st.dataframe(
                    st.session_state.weighted.style.format({c: "{:.6f}" for c in _active_criteria_names()}),
                    use_container_width=True, hide_index=True
                )

            with st.expander("4. Solusi ideal positif (A+) dan negatif (A−)"):
                st.caption(
                    "A+ dan A− ditentukan berdasarkan arah preferensi setiap kriteria: maksimum untuk benefit dan minimum untuk cost."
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
