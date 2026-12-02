# DSS AHP–TOPSIS Cloud Storage — Demo Tugas Kuliah

## Isi aplikasi
- Dashboard
- Data 20 alternatif
- Input 28 perbandingan AHP
- Perhitungan bobot dan CR
- TOPSIS dinamis dan validasi CR < 0,10
- Ranking, grafik, dan ekspor CSV
- Mode bobot referensi paper sebagai pembanding

## Menjalankan aplikasi
Pastikan Python 3.10+ terpasang, lalu dari folder proyek jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

## Catatan
Dataset adalah snapshot historis Mateen et al. (2021), bukan paket layanan terkini.
Paper sumber menerapkan AHP. TOPSIS merupakan pengembangan tugas ini.
Semua kriteria diperlakukan sebagai benefit; nilai rentang menggunakan batas atas;
Unlimited repository dibatasi 250.000 GB; dan OS dihitung dari platform yang tercantum.
TOPSIS hanya dapat dijalankan jika CR < 0,10.


## Skenario eksperimen AHP
Pada halaman **AHP – Bobot Kriteria**, pilih salah satu dari 10 skenario eksperimen lalu klik **Muat skenario terpilih**. Nilai 28 perbandingan akan terisi otomatis dan tetap dapat diedit. Klik **Hitung bobot dan uji konsistensi** untuk menghitung bobot serta CR. Skenario disediakan untuk pengujian aplikasi, bukan bobot resmi dari paper.


## Versi dependensi
Pandas dipatok pada versi `2.3.3` untuk menjaga konsistensi lingkungan instalasi. Instal dependensi dengan `python -m pip install -r requirements.txt`.


## 10 sumber bobot AHP
Halaman **AHP – Bobot Kriteria** menyediakan 10 pilihan langsung pada bagian **Sumber bobot**:
- 9 kombinasi eksperimen AHP (CPU, Repository, OS, Mobile Access, Synchronization, Sharing, Free Storage, Trial Period dominan, dan preferensi kontradiktif).
- 1 bobot referensi paper Mateen et al. (2021).

Setelah sumber dipilih, aplikasi otomatis membentuk matriks AHP, menghitung bobot dengan geometric mean, menghitung CR, serta menampilkan tabel dan grafik bobot. TOPSIS hanya dapat dijalankan jika CR < 0,10. Tidak ada lagi dropdown pemilihan skenario atau tombol muat skenario.
