# SleepMind --- Project Specification

## Multi-Agent System untuk Analisis Pola Tidur dan Performa Kognitif

> Dokumen ini merupakan pedoman utama pengembangan proyek tugas besar
> Kecerdasan Artifisial dan Penerapannya. Gunakan sebagai acuan saat
> membangun kode, orkestrasi agent, model machine learning, dan
> dashboard melalui Antigravity.

------------------------------------------------------------------------

## 1. Ringkasan Proyek

**Nama proyek:** SleepMind\
**Domain:** Kesehatan\
**Fokus:** Analisis hubungan pola tidur dan faktor gaya hidup dengan
performa kognitif individu.\
**Pendekatan:** Multi-Agent System (MAS) menggunakan LangGraph dan
LangChain.

SleepMind merupakan sistem berbasis Multi-Agent System yang mengolah
data tidur, gaya hidup, karakteristik individu, dan hasil pengukuran
kognitif. Sistem mengoordinasikan beberapa agent dengan tanggung jawab
analisis yang berbeda untuk menghasilkan penilaian kognitif,
interpretasi faktor-faktor yang berkaitan, serta rekomendasi kebiasaan
tidur dan aktivitas pendukung.

Fokus utama sistem adalah tiga dimensi performa kognitif:

1.  Perhatian dan kontrol inhibisi, direpresentasikan oleh Stroop Task
    Reaction Time.
2.  Memori kerja, direpresentasikan oleh N-Back Accuracy.
3.  Kewaspadaan dan kecepatan respons, direpresentasikan oleh
    Psychomotor Vigilance Task (PVT) Reaction Time.

Sistem tidak ditujukan untuk mendiagnosis gangguan tidur, memberikan
diagnosis medis, atau membuktikan hubungan sebab-akibat. Hasil analisis
harus disampaikan sebagai pola, asosiasi, atau indikasi berdasarkan data
yang tersedia.

## 2. Kesesuaian dengan Instruksi Tugas Besar

Mengacu pada PPT Instruksi Tugas Besar Kelas Kecerdasan Artifisial dan
Penerapannya Semester Ganjil 2026/2027:

  -----------------------------------------------------------------------
  Ketentuan PPT                       Implementasi SleepMind
  ----------------------------------- -----------------------------------
  Studi kasus dari sektor kesehatan   Sektor kesehatan: pola tidur dan
  atau pendidikan                     performa kognitif

  Dataset bersumber dari Kaggle atau  Dataset utama berasal dari Kaggle
  UCI                                 

  Framework LangGraph dan LangChain   LangGraph untuk orkestrasi,
                                      LangChain untuk integrasi komponen
                                      LLM

  Minimal tiga agent yang saling      Rancangan awal enam agent dengan
  memiliki relasi                     alur komunikasi dan state bersama

  Salah satu agent menggunakan AI     Agent kognitif menggunakan model
  service (klasifikasi, klasterisasi, machine learning untuk tugas
  dan sebagainya) atau chatbot RAG    prediksi/penilaian yang ditetapkan
                                      setelah audit data

  Antarmuka tidak diwajibkan          Dashboard akan dibuat sebagai
                                      sarana interaksi dan demonstrasi

  Visualisasi hasil orkestrasi MAS    Dashboard menampilkan alur agent,
  wajib ada                           status eksekusi, dan hasil
                                      komunikasi/orchestrator
  -----------------------------------------------------------------------

**Catatan:** PPT menyebut minimal tiga agent, bukan maksimal tiga agent.
Enam agent merupakan rancangan awal, bukan kewajiban. Jumlah dan
pembagian agent harus dipertahankan hanya jika setiap agent memiliki
fungsi yang berbeda dan kontribusi nyata terhadap proses.

### Bobot penilaian

-   Kompleksitas orkestrasi MAS: 40%
-   Ketepatan solusi terhadap studi kasus: 20%
-   Kesesuaian dengan instruksi tugas besar: 20%
-   Keberhasilan fungsional: 20%

Prioritaskan orkestrasi yang benar-benar berjalan: parallel execution,
conditional routing, shared state, integrasi output, dan
feedback/re-analysis loop yang terkontrol. Jangan sekadar membuat enam
chatbot yang berjalan berurutan.

## 3. Dataset

### 3.1 Dataset utama

**Nama:** Sleep Deprivation and Cognitive Performance\
**Sumber utama:** Kaggle\
**Link Kaggle:**
https://www.kaggle.com/datasets/sacramentotechnology/sleep-deprivation-and-cognitive-performance\
**Referensi OpenML:**
https://www.openml.org/search?id=46754&sort=runs&type=data\
**Dokumentasi variabel NeuroDataSets:**
https://lightbluetitan.github.io/neurodatasets/reference/sleep_deprivation_tbl_df.html

Deskripsi katalog menyebutkan dataset berisi 60 partisipan dan variabel
terkait durasi tidur, kualitas tidur, kantuk pada siang hari, performa
kognitif, regulasi emosi, demografi, dan gaya hidup. Deskripsi katalog
mengaitkannya dengan studi tahun 2024 di Timur Tengah. Namun, publikasi
primer dan prosedur pengumpulan data perlu diverifikasi lebih lanjut
sebelum membuat klaim ilmiah tentang asal-usul dan validitas
pengukurannya.

**Peringatan versi:** OpenML memiliki catatan versi dengan 14 fitur dan
versi lain dengan 13 fitur (pada versi lain `Participant_ID` dihapus).
Dokumentasi NeuroDataSets menjelaskan 14 variabel. Oleh karena itu,
jangan mengasumsikan file CSV yang diunduh pasti identik dengan salah
satu versi katalog.

### 3.2 Daftar variabel yang didokumentasikan

  -----------------------------------------------------------------------------
  Variabel                      Makna                   Peran yang direncanakan
  ----------------------------- ----------------------- -----------------------
  `Participant_ID`              Identitas unik          Identifier; jangan
                                partisipan              digunakan sebagai fitur
                                                        prediksi

  `Sleep_Hours`                 Rata-rata durasi tidur  Fitur tidur
                                per malam               

  `Sleep_Quality_Score`         Skor kualitas tidur     Fitur tidur
                                yang dilaporkan         

  `Daytime_Sleepiness`          Tingkat kantuk pada     Fitur tidur
                                siang hari              

  `Stroop_Task_Reaction_Time`   Waktu respons pada tes  Indikator kognitif
                                Stroop                  

  `N_Back_Accuracy`             Akurasi tes memori      Indikator kognitif
                                kerja N-Back            

  `Emotion_Regulation_Score`    Skor regulasi emosi     Indikator pendukung

  `PVT_Reaction_Time`           Waktu respons pada      Indikator kognitif
                                Psychomotor Vigilance   
                                Task                    

  `Age`                         Usia partisipan         Variabel konteks

  `Gender`                      Gender partisipan       Variabel konteks

  `BMI`                         Body Mass Index         Variabel konteks

  `Caffeine_Intake`             Konsumsi kafein         Faktor gaya hidup

  `Physical_Activity_Level`     Tingkat aktivitas fisik Faktor gaya hidup

  `Stress_Level`                Tingkat stres yang      Faktor psikologis
                                dilaporkan              
  -----------------------------------------------------------------------------

Makna, satuan, rentang, dan arah interpretasi setiap kolom wajib
diperiksa dari file aktual dan dokumentasi yang dapat dipercaya. Jangan
mengasumsikan satuan waktu, skala skor, atau kategori tertentu tanpa
verifikasi.

### 3.3 Aturan audit dataset sebelum pengembangan model

Sebelum membangun agent atau model, buat proses pemeriksaan dataset yang
menampilkan:

1.  Nama file, jumlah baris, jumlah kolom, dan nama kolom aktual.
2.  Tipe data setiap kolom.
3.  Missing values dan duplikasi.
4.  Rentang minimum, maksimum, mean, median, dan standar deviasi untuk
    kolom numerik.
5.  Nilai unik dan distribusi untuk kolom kategorikal.
6.  Pemeriksaan nilai tidak masuk akal dan kemungkinan outlier.
7.  Pemeriksaan identifier dan potensi kebocoran data.
8.  Konfirmasi apakah file aktual memiliki seluruh variabel yang
    didokumentasikan.

Jika kolom tidak ditemukan, sistem harus memberikan peringatan yang
jelas dan menyesuaikan proses. Jangan membuat kolom palsu atau mengisi
nilai berdasarkan tebakan.

### 3.4 Keterbatasan dataset

-   Jumlah observasi hanya 60, sehingga risiko overfitting tinggi.
-   Dataset berukuran kecil tidak mendukung klaim generalisasi yang
    kuat.
-   Sumber dan metode pengumpulan data primer belum terverifikasi
    sepenuhnya.
-   Data bersifat observasional; analisis tidak boleh diklaim
    membuktikan sebab-akibat.
-   Hasil model harus disertai metrik evaluasi dan keterbatasan.
-   Jangan membuat data sintetis atau duplikasi baris untuk mengklaim
    peningkatan ukuran sampel.
-   Jangan membuat kategori performa tinggi/sedang/rendah tanpa dasar
    metodologis yang dijelaskan.

## 4. Tujuan dan Ruang Lingkup Sistem

### 4.1 Tujuan

1.  Mengidentifikasi profil tidur individu berdasarkan durasi, kualitas
    tidur, dan kantuk siang hari.
2.  Menganalisis indikator performa kognitif pada perhatian, memori
    kerja, serta kewaspadaan.
3.  Mempertimbangkan faktor gaya hidup dan psikologis sebagai konteks
    interpretasi.
4.  Mengintegrasikan hasil analisis beberapa agent.
5.  Menyediakan interpretasi dan rekomendasi kebiasaan yang relevan
    dengan data.

### 4.2 Di luar ruang lingkup

-   Diagnosis insomnia, sleep apnea, depresi, atau kondisi medis lain.
-   Klaim bahwa tidur merupakan satu-satunya penyebab perubahan performa
    kognitif.
-   Penilaian produktivitas kerja.
-   Penilaian kelayakan seseorang untuk bekerja atau berkendara.
-   Rekomendasi obat, suplemen, atau terapi medis.
-   Klaim bahwa hasil untuk 60 partisipan mewakili seluruh populasi.

## 5. Rancangan Multi-Agent System

Rancangan awal terdiri dari enam agent. Implementasi akhir boleh
menggabungkan agent jika audit menunjukkan pemisahan tersebut tidak
memberi nilai tambah. Setiap agent harus menerima input terstruktur dan
menghasilkan output terstruktur.

### Agent 1 --- Sleep Pattern Analyst

**Tanggung jawab:** - Menganalisis `Sleep_Hours`. - Menganalisis
`Sleep_Quality_Score`. - Menganalisis `Daytime_Sleepiness`. -
Menghasilkan ringkasan profil tidur dan menandai nilai yang perlu
diperiksa.

**Output terstruktur:** - `sleep_profile` - `sleep_observations` -
`data_quality_flags` - `limitations`

Agent tidak boleh menyimpulkan diagnosis gangguan tidur.

### Agent 2 --- Lifestyle & Psychological Analyst

**Tanggung jawab:** - Menganalisis `Caffeine_Intake`. - Menganalisis
`Physical_Activity_Level`. - Menganalisis `Stress_Level`. - Menganalisis
`Emotion_Regulation_Score`. - Menjelaskan faktor pendukung yang mungkin
relevan untuk membaca profil kognitif.

**Output terstruktur:** - `lifestyle_profile` -
`psychological_context` - `observed_patterns` - `limitations`

Jangan mengklaim faktor-faktor ini menyebabkan perubahan kognitif hanya
berdasarkan asosiasi.

### Agent 3 --- Attention & Alertness Analyst

**Tanggung jawab:** - Mengolah `Stroop_Task_Reaction_Time`. - Mengolah
`PVT_Reaction_Time`. - Menilai indikator perhatian, kontrol inhibisi,
kewaspadaan, dan kecepatan respons. - Menggunakan model machine learning
hanya setelah target, fitur, dan kelayakan data ditetapkan melalui
audit.

**Output terstruktur:** - `attention_assessment` -
`alertness_assessment` - `model_prediction` (jika model valid
tersedia) - `evaluation_metrics` - `limitations`

### Agent 4 --- Working Memory Analyst

**Tanggung jawab:** - Mengolah `N_Back_Accuracy`. - Menilai indikator
memori kerja. - Menggunakan model machine learning hanya jika rancangan
prediksi dapat dievaluasi secara bertanggung jawab.

**Output terstruktur:** - `working_memory_assessment` -
`model_prediction` (jika model valid tersedia) - `evaluation_metrics` -
`limitations`

### Agent 5 --- Cognitive Integration Analyst

**Tanggung jawab:** - Menggabungkan output Agent 1--4. -
Mempertimbangkan `Age`, `Gender`, dan `BMI` sebagai variabel konteks
bila relevan. - Membaca pola antara tidur, gaya hidup, dan indikator
kognitif. - Mengidentifikasi hasil yang konsisten, berbeda, atau belum
cukup didukung data. - Meminta analisis ulang jika ada data atau hasil
agent yang belum lengkap.

**Output terstruktur:** - `integrated_cognitive_profile` -
`cross_domain_observations` - `evidence_strength` -
`follow_up_requests` - `limitations`

Agent ini harus membedakan hasil pengukuran langsung, prediksi model,
dan interpretasi.

### Agent 6 --- Recommendation Agent

**Tanggung jawab:** - Menggunakan hasil integrasi Agent 5. - Menyusun
rekomendasi edukatif mengenai kebiasaan tidur dan faktor gaya hidup. -
Menyesuaikan rekomendasi dengan data yang benar-benar tersedia. -
Menyertakan alasan dan keterbatasan rekomendasi.

**Output terstruktur:** - `summary` - `recommendations` -
`supporting_observations` - `safety_note`

Jangan memberikan diagnosis atau rekomendasi medis. Jika data tidak
cukup, agent harus menyatakan bahwa rekomendasi bersifat umum.

## 6. Rancangan Orkestrasi LangGraph

Gunakan LangGraph sebagai pengatur alur, bukan sekadar pemanggil agent
satu per satu.

### 6.1 Alur utama yang disarankan

1.  `START`
2.  Validasi input dan dataset.
3.  Agent 1 dan Agent 2 berjalan secara paralel jika input tersedia.
4.  Agent 3 dan Agent 4 menjalankan penilaian kognitif secara paralel.
5.  Agent 5 mengintegrasikan seluruh hasil.
6.  Conditional routing:
    -   Jika output penting tidak tersedia atau tidak konsisten, minta
        analisis ulang dari agent terkait.
    -   Jika hasil memadai, lanjutkan.
    -   Jika data tidak cukup, tandai keterbatasan dan jangan memaksakan
        kesimpulan.
7.  Agent 6 menyusun rekomendasi.
8.  Simpan hasil dan ringkasan trace orkestrasi.
9.  `END`.

### 6.2 Prinsip orkestrasi

-   Gunakan shared state yang terdefinisi.
-   Setiap agent memiliki input dan output yang eksplisit.
-   Gunakan parallel execution untuk pekerjaan yang independen.
-   Gunakan conditional edges untuk keputusan alur.
-   Batasi jumlah iterasi feedback loop agar tidak terjadi loop tanpa
    akhir.
-   Catat agent yang dipanggil, waktu/status eksekusi, input ringkas,
    output, dan alasan routing.
-   Tangani error agent tanpa membuat seluruh aplikasi crash.
-   Jangan mengirim data pribadi yang tidak diperlukan ke layanan LLM.
-   Pastikan hasil final dapat ditelusuri ke output agent dan kolom
    dataset.

### 6.3 Skema state konseptual

State minimal dapat memuat:

``` python
class SleepMindState(TypedDict):
    input_record: dict
    data_validation: dict
    sleep_analysis: dict
    lifestyle_analysis: dict
    attention_analysis: dict
    memory_analysis: dict
    cognitive_integration: dict
    recommendation: dict
    routing_decision: str
    retry_count: int
    agent_trace: list
    errors: list
```

Sesuaikan implementasi dengan versi LangGraph yang digunakan. Jangan
menganggap skema di atas sebagai implementasi final yang wajib persis.

## 7. Machine Learning

PPT mewajibkan minimal satu agent memiliki model AI service seperti
klasifikasi atau klasterisasi, atau chatbot RAG. SleepMind direncanakan
menggunakan machine learning agar terdapat proses analitik yang dapat
dievaluasi.

### 7.1 Prinsip pemilihan model

-   Mulai dari baseline sederhana.
-   Pertimbangkan Linear Regression atau Random Forest Regressor untuk
    target numerik.
-   Klasifikasi hanya digunakan jika label kelas memiliki dasar yang
    sah.
-   Jangan membuat label performa kognitif secara arbitrer.
-   Jangan memakai `Participant_ID` sebagai fitur.
-   Pisahkan fitur dan target secara eksplisit.
-   Hindari data leakage, khususnya memasukkan target atau variabel
    turunan target ke fitur.
-   Untuk data kecil, gunakan cross-validation yang sesuai dan laporkan
    variasi metrik.
-   Bandingkan model dengan baseline sederhana.
-   Laporkan MAE/RMSE/R² untuk regresi atau precision/recall/F1 dan
    confusion matrix untuk klasifikasi, sesuai jenis tugas.
-   Jika data terlalu sedikit atau target tidak layak, gunakan analisis
    statistik deskriptif sebagai dukungan dan dokumentasikan
    keterbatasan. Namun, pastikan persyaratan AI service pada PPT tetap
    dipenuhi melalui pendekatan yang dapat dipertanggungjawabkan.

### 7.2 Target model

Target belum dikunci. Kandidat yang perlu dievaluasi:

-   `N_Back_Accuracy` sebagai target regresi.
-   `Stroop_Task_Reaction_Time` sebagai target regresi.
-   `PVT_Reaction_Time` sebagai target regresi.

Tentukan satu target utama atau beberapa eksperimen terpisah setelah
audit distribusi, kualitas data, ukuran sampel, dan hubungan
fitur-target. Jangan mengklaim model memprediksi kondisi kognitif umum
hanya dari satu skor tes.

## 8. Rekomendasi dan Interpretasi LLM

LLM digunakan terutama untuk: - Merangkum output agent. - Menjelaskan
temuan dalam bahasa yang mudah dipahami. - Menghubungkan hasil tidur,
gaya hidup, dan indikator kognitif secara hati-hati. - Menyusun
rekomendasi edukatif yang tidak bersifat medis.

LLM tidak boleh: - Mengarang angka, hasil tes, atau temuan statistik. -
Mengubah prediksi model menjadi fakta pengukuran. - Menyimpulkan
sebab-akibat dari data observasional. - Menyatakan diagnosis. - Memberi
rekomendasi yang tidak didukung input.

Gunakan structured output/schema untuk komunikasi antar-agent. Simpan
sumber angka dan nama variabel agar penjelasan dapat ditelusuri.

## 9. Dashboard

Antarmuka tidak diwajibkan oleh PPT, tetapi dashboard akan dibuat untuk
mempermudah demonstrasi dan menampilkan visualisasi orkestrasi MAS.

**Rekomendasi teknologi:** Streamlit untuk dashboard, Python untuk
pipeline data dan model, LangGraph untuk orkestrasi, LangChain untuk
integrasi LLM.

### 9.1 Halaman dashboard yang disarankan

**A. Overview** - Nama dan deskripsi SleepMind. - Jumlah data yang
berhasil dimuat. - Status audit dataset. - Ringkasan dimensi tidur dan
kognitif. - Catatan keterbatasan dataset.

**B. Dataset Explorer** - Preview tabel. - Daftar kolom dan tipe data. -
Missing values. - Statistik deskriptif. - Distribusi fitur utama.

**C. Individual Cognitive Assessment** - Pilih partisipan dari
dataset. - Tampilkan profil tidur. - Tampilkan hasil Stroop, N-Back, dan
PVT. - Tampilkan konteks gaya hidup. - Tampilkan interpretasi dan
rekomendasi. - Bedakan nilai aktual dan prediksi model.

**D. Multi-Agent Workflow** - Visualisasikan graph LangGraph. -
Tampilkan agent yang sedang/ telah dijalankan. - Tampilkan status
berhasil/gagal. - Tampilkan ringkasan output masing-masing agent. -
Tampilkan conditional routing dan feedback loop yang terjadi. -
Tampilkan trace orkestrasi untuk demonstrasi penilaian.

**E. Model Evaluation** - Nama target dan fitur yang digunakan. -
Baseline dan model terpilih. - Strategi validasi. - Metrik evaluasi. -
Grafik aktual vs prediksi untuk regresi atau confusion matrix untuk
klasifikasi. - Peringatan keterbatasan ukuran sampel.

**F. Final Recommendation** - Ringkasan hasil. - Faktor yang berkaitan
berdasarkan data. - Rekomendasi edukatif. - Keterbatasan interpretasi.

### 9.2 Prinsip dashboard

-   Dashboard harus berfungsi, bukan hanya mockup statis.
-   Gunakan visualisasi yang membantu menjelaskan hasil.
-   Jangan menampilkan angka prediksi palsu.
-   Berikan pesan yang jelas saat data/model/LLM tidak tersedia.
-   Pastikan visualisasi workflow berasal dari eksekusi LangGraph yang
    nyata, bukan diagram dekoratif saja.

## 10. Teknologi dan Struktur Proyek

### 10.1 Teknologi

-   Python
-   LangGraph
-   LangChain
-   Scikit-learn
-   Pandas dan NumPy
-   Streamlit
-   Plotly atau Matplotlib
-   LLM provider melalui konfigurasi environment variable

Jangan mengunci provider LLM di source code. Gunakan `.env` dan
`.env.example`. Jangan pernah menaruh API key di repository.

### 10.2 Struktur folder yang disarankan

``` text
sleepmind/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── config/
│   └── settings.py
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   ├── validator.py
│   │   └── preprocessing.py
│   ├── agents/
│   │   ├── sleep_agent.py
│   │   ├── lifestyle_agent.py
│   │   ├── attention_agent.py
│   │   ├── memory_agent.py
│   │   ├── integration_agent.py
│   │   └── recommendation_agent.py
│   ├── models/
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── evaluate.py
│   ├── graph/
│   │   ├── state.py
│   │   ├── nodes.py
│   │   ├── routing.py
│   │   └── workflow.py
│   ├── services/
│   │   └── llm_service.py
│   └── utils/
│       ├── logging_config.py
│       └── metrics.py
├── artifacts/
│   └── models/
└── tests/
    ├── test_data_validation.py
    ├── test_agents.py
    └── test_workflow.py
```

Struktur dapat disederhanakan bila diperlukan, tetapi pisahkan data,
agent, model, graph, service, dan dashboard agar kode mudah dirawat.

## 11. Tahapan Implementasi

Kerjakan secara bertahap. Jangan langsung membangun seluruh agent dan
dashboard sekaligus.

### Tahap 1 --- Audit dataset

-   Unduh dataset dari Kaggle.
-   Letakkan file CSV di `data/raw/`.
-   Periksa nama kolom, tipe data, distribusi, missing values, dan
    duplikasi.
-   Catat versi dataset yang digunakan.
-   Verifikasi makna dan satuan variabel.
-   Hasil tahap ini: laporan audit dataset.

### Tahap 2 --- Exploratory Data Analysis

-   Analisis distribusi durasi dan kualitas tidur.
-   Analisis distribusi setiap pengukuran kognitif.
-   Analisis korelasi secara hati-hati.
-   Periksa kemungkinan outlier.
-   Hasil tahap ini: ringkasan EDA dan keputusan fitur-target.

### Tahap 3 --- Model AI

-   Tentukan target yang layak.
-   Buat baseline.
-   Latih model sederhana.
-   Evaluasi dengan validasi yang sesuai untuk sampel kecil.
-   Simpan model dan metrik.
-   Hasil tahap ini: model yang dapat dipanggil agent.

### Tahap 4 --- Implementasi agent

-   Implementasikan setiap agent secara modular.
-   Tetapkan schema input-output.
-   Uji agent secara individual.
-   Pastikan agent tidak mengarang data yang tidak tersedia.

### Tahap 5 --- Orkestrasi LangGraph

-   Buat shared state.
-   Hubungkan node agent.
-   Implementasikan parallel execution.
-   Implementasikan conditional routing.
-   Implementasikan feedback loop dengan batas iterasi.
-   Simpan trace workflow.
-   Hasil tahap ini: MAS berjalan end-to-end.

### Tahap 6 --- Dashboard

-   Bangun overview dan dataset explorer.
-   Bangun individual assessment.
-   Integrasikan workflow visualizer.
-   Tampilkan evaluasi model.
-   Tampilkan rekomendasi akhir.

### Tahap 7 --- Pengujian

-   Uji validasi data.
-   Uji setiap agent.
-   Uji alur LangGraph.
-   Uji kondisi error dan data tidak lengkap.
-   Uji dashboard dari awal hingga hasil akhir.
-   Dokumentasikan hasil pengujian.

## 12. Kriteria Keberhasilan

Proyek dianggap memenuhi tujuan implementasi apabila:

1.  Dataset aktual dapat dimuat dan divalidasi.
2.  Sistem menggunakan LangGraph dan LangChain.
3.  Minimal tiga agent saling berkomunikasi melalui orkestrasi.
4.  Terdapat minimal satu agent yang menggunakan model AI service yang
    dapat dievaluasi.
5.  Output agent tersimpan dalam shared state dan digunakan agent lain.
6.  Conditional routing atau parallel execution berjalan nyata.
7.  Visualisasi orkestrasi menunjukkan eksekusi aktual.
8.  Dashboard dapat menjalankan alur analisis sampai hasil akhir.
9.  Sistem menampilkan keterbatasan dan tidak membuat klaim medis.
10. Instruksi menjalankan proyek terdokumentasi.

## 13. Instruksi Penting untuk Antigravity

Gunakan dokumen ini sebagai spesifikasi proyek dan ikuti prinsip
berikut:

-   Jangan langsung menghasilkan seluruh aplikasi dalam satu langkah.
-   Mulai dengan memeriksa file dan struktur proyek yang sudah ada.
-   Implementasikan proyek per tahap dan pastikan setiap tahap dapat
    dijalankan.
-   Jangan mengarang data, kolom, hasil statistik, hasil model, atau
    sumber ilmiah.
-   Jangan mengasumsikan CSV memiliki 14 kolom sebelum memeriksanya.
-   Jangan membuat label klasifikasi tanpa dasar yang dapat dijelaskan.
-   Jangan menggunakan `Participant_ID` sebagai fitur.
-   Jangan menggunakan data uji saat training atau preprocessing yang
    menyebabkan data leakage.
-   Jangan menampilkan prediksi sebagai hasil pengukuran aktual.
-   Jangan membuat workflow visualization yang tidak terhubung ke
    eksekusi LangGraph.
-   Gunakan error handling, logging, dan konfigurasi environment.
-   Buat kode yang modular, mudah dibaca, dan sesuai kemampuan
    pengembangan tugas besar.
-   Setelah setiap tahap, jelaskan file yang dibuat/diubah, cara
    menjalankan, hasil pengujian, dan pekerjaan yang belum selesai.
-   Jika terdapat keputusan metodologis yang belum dapat ditentukan dari
    data atau dokumen ini, berhenti dan jelaskan opsi beserta
    konsekuensinya sebelum mengunci implementasi.

**Prioritas pertama Antigravity: lakukan Tahap 1 (audit dataset)
terlebih dahulu. Jangan mulai membangun model atau agent sebelum
struktur dan kualitas data aktual diketahui.**

## 14. Referensi

1.  Kaggle --- Sleep Deprivation and Cognitive Performance:\
    https://www.kaggle.com/datasets/sacramentotechnology/sleep-deprivation-and-cognitive-performance

2.  OpenML --- Dataset ID 46754:\
    https://www.openml.org/search?id=46754&sort=runs&type=data

3.  OpenML --- Dataset ID 46897 (versi lain):\
    https://www.openml.org/search?id=46897&sort=runs&type=data

4.  NeuroDataSets --- Dokumentasi variabel:\
    https://lightbluetitan.github.io/neurodatasets/reference/sleep_deprivation_tbl_df.html

5.  Instruksi Tugas Besar AI dan Penerapannya, Semester Ganjil 2026/2027
    --- materi yang diberikan pengguna.

------------------------------------------------------------------------

## Catatan Status Konsep

Dokumen ini adalah spesifikasi awal pengembangan. Hal yang masih harus
divalidasi sebelum implementasi final:

-   File CSV aktual dan versi dataset.
-   Satuan serta definisi operasional setiap variabel.
-   Kredibilitas sumber dan publikasi primer dataset.
-   Target dan fitur machine learning yang layak.
-   Kelayakan pemisahan enam agent berdasarkan kebutuhan orkestrasi.
-   Provider LLM dan konfigurasi layanan yang tersedia.

Keputusan final harus didasarkan pada hasil audit dataset dan pengujian,
bukan asumsi.
