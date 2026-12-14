# Ringkasan Berita IndoBERT

Demo peringkasan ekstraktif berita Bahasa Indonesia. Model IndoBERT (`indobenchmark/indobert-base-p1`)
di-fine-tune dengan format BERTSum pada dataset Liputan6, lalu memilih 2 kalimat terpenting dengan trigram blocking.

- Model: https://huggingface.co/rexsais12/ringkasan-indobert (diunduh otomatis saat aplikasi pertama kali jalan)
- Hasil uji (10.970 artikel, ROUGE F1): ROUGE-1 0,3938 · ROUGE-2 0,2181 · ROUGE-L 0,3203

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Program Studi Teknik Informatika, Universitas Trunojoyo Madura. Hanya untuk keperluan riset dan pendidikan.
