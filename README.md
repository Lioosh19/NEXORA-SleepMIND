# SleepMind

Multi-Agent System (LangGraph + LangChain + Scikit-learn + Streamlit) untuk analisis pola tidur, faktor gaya hidup, dan indikator performa kognitif (**Stroop Task**, **N-Back**, dan **PVT**).

## Cara Menjalankan

1. **Siapkan Environment (Opsional untuk LLM):**
   Salin `.env.example` menjadi `.env` dan isi `GROQ_API_KEY` atau `OPENAI_API_KEY`. Jika tidak diisi, sistem tetap berjalan menggunakan *deterministic fallback* yang terstruktur.

2. **Audit Dataset (Tahap 1) & EDA (Tahap 2):**
   ```powershell
   python scripts/run_audit.py
   python scripts/run_eda.py
   ```

3. **Training & Evaluasi Model ML (Tahap 3):**
   ```powershell
   python scripts/train_models.py
   ```

4. **Jalankan Pengujian (Tahap 7):**
   ```powershell
   python -m pytest -v
   ```

5. **Jalankan Dashboard Streamlit (Tahap 6):**
   ```powershell
   streamlit run app.py
   ```
