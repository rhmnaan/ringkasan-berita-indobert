"""Ringkasan Berita IndoBERT: demo peringkasan ekstraktif berita Bahasa Indonesia.

Model: indobenchmark/indobert-base-p1 yang di-fine-tune (format BERTSum) pada dataset Liputan6.
Bobot model (best_model.pt) diunduh otomatis dari Hugging Face: rexsais12/ringkasan-indobert.
"""
import html
import os
import re
import traceback
import zipfile
from html.parser import HTMLParser

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, list_repo_files
try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    # transformers dimuat "lazy"; bila dua sesi pertama berjalan bersamaan, import bisa gagal sesaat -> coba lagi
    import time
    time.sleep(3)
    from transformers import AutoModel, AutoTokenizer

MODEL_REPO = "rexsais12/ringkasan-indobert"
BASE_MODEL = "indobenchmark/indobert-base-p1"
MAX_LEN = 512

st.set_page_config(page_title="Ringkasan Berita IndoBERT", page_icon="📰", layout="wide")

# ---------------------------------------------------------------------------
# Tampilan (gaya editorial: judul serif, garis tipis, satu aksen merah)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
:root { --merah:#B3261E; --tinta:#1A1A1A; --abu:#5F6B78; --garis:#D9DDE2; }
.block-container { max-width: 1180px; padding-top: 2.2rem; }
h1, h2, h3, .serif { font-family: Georgia, 'Times New Roman', serif !important; color: var(--tinta); }
.masthead { border-top: 3px solid var(--tinta); border-bottom: 1px solid var(--tinta);
            padding: .35rem 0; display:flex; justify-content:space-between;
            font: 600 .72rem/1.4 Arial, sans-serif; letter-spacing:.12em; color:var(--abu); text-transform:uppercase; }
.judul { font: 700 2.6rem/1.15 Georgia, serif; color: var(--tinta); margin: 1.1rem 0 .4rem; }
.dek { font: italic 1.08rem/1.5 Georgia, serif; color: var(--abu); margin-bottom: 1.4rem; max-width: 820px; }
.kicker { font: 700 .72rem Arial, sans-serif; letter-spacing:.14em; color: var(--merah); text-transform: uppercase; margin-bottom:.35rem; }
.ringkasan { font: 1.12rem/1.65 Georgia, serif; color: var(--tinta); border-left: 3px solid var(--merah);
             padding: .2rem 0 .2rem 1rem; margin: .2rem 0 1rem; }
.statistik { display:flex; gap:2.2rem; border-top:1px solid var(--garis); padding-top:.8rem; }
.statistik div b { display:block; font: 700 1.6rem Georgia, serif; color: var(--tinta); }
.statistik div span { font: .78rem Arial, sans-serif; color: var(--abu); }
.kal { display:grid; grid-template-columns: 2.2rem 1fr 7.5rem; gap:.9rem; align-items:start;
       padding:.65rem 0; border-bottom:1px solid var(--garis); font: .95rem/1.55 Arial, sans-serif; color:#333; }
.kal.pilih { color: var(--tinta); }
.kal.pilih .teks { background: #FBEDEC; padding: .1rem .35rem; margin-left:-.35rem; }
.kal .no { font: 700 1rem Georgia, serif; color: #B0B7C0; }
.kal.pilih .no { color: var(--merah); }
.skor { font: .78rem Arial, sans-serif; color: var(--abu); text-align:right; }
.bar { height:5px; background:#EEF0F2; margin-top:.3rem; }
.bar i { display:block; height:5px; background:#8A94A0; }
.kal.pilih .bar i { background: var(--merah); }
.catatan { font: .8rem Arial, sans-serif; color: var(--abu); }
.footer { border-top:1px solid var(--tinta); margin-top:2.5rem; padding-top:.6rem; font: .78rem Arial, sans-serif; color: var(--abu); }
div.stButton > button[kind="primary"] { background: var(--merah); border-color: var(--merah); }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model (sama persis dengan kelas IndoBertSum di notebook)
# ---------------------------------------------------------------------------
class IndoBertSum(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.bert = AutoModel.from_pretrained(name)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, ids, att, seg, cls):
        h = self.bert(input_ids=ids, attention_mask=att, token_type_ids=seg).last_hidden_state
        sv = h[torch.arange(h.size(0), device=h.device).unsqueeze(1), cls]
        return self.head(self.drop(sv)).squeeze(-1)


def download_weights():
    """Cari file bobot di repo HF (best_model.pt / .zip / .bin), unduh, dan ekstrak bila berupa ZIP biasa."""
    token = os.getenv("HF_TOKEN")
    files = list_repo_files(MODEL_REPO, token=token)
    kandidat = [f for f in files if f.endswith((".pt", ".pth", ".bin", ".zip"))]
    if not kandidat:
        raise FileNotFoundError(f"Tidak ada file model (.pt/.zip) di {MODEL_REPO}. Isi repo: {files}")
    nama = sorted(kandidat, key=lambda f: (not f.startswith("best_model"), not f.endswith(".pt")))[0]
    path = hf_hub_download(MODEL_REPO, nama, token=token)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            # checkpoint torch sendiri juga berformat ZIP (berisi data.pkl); hanya ekstrak bila di dalamnya ada file .pt
            isi_pt = [n for n in z.namelist() if n.endswith((".pt", ".pth"))]
            if isi_pt:
                tujuan = os.path.join(os.path.dirname(path), "_ekstrak")
                path = z.extract(isi_pt[0], tujuan)
    return path


@st.cache_resource(show_spinner="Memuat model IndoBERT (hanya sekali, ±1 menit)...")
def load_model():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = IndoBertSum(BASE_MODEL)
    path = os.getenv("MODEL_FILE") or download_weights()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return tok, model


# ---------------------------------------------------------------------------
# Praproses (mengikuti utils_ringkasan.py) dan inferensi
# ---------------------------------------------------------------------------
PREFIX_RE = re.compile(r"^\s*Liputan6\s*\.\s*com\s*,\s*[^:]{1,40}:\s*", re.I)
SENT_RE = re.compile(r'(?<=[.!?])\s+(?=["\'(A-Z0-9])')
WORD_RE = re.compile(r"\w+")


def split_sentences(text):
    text = PREFIX_RE.sub("", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in SENT_RE.split(text) if len(s.split()) >= 2]


def to_liputan6_style(sent):
    # data latih memisahkan tanda baca dengan spasi ("Jakarta , Senin ."); angka 3.5 / 1,2 dibiarkan
    s = re.sub(r"(?<!\d)([.,])|([.,])(?!\d)", lambda m: f" {m.group(0)} ", sent)
    s = re.sub(r'([!?;:()"])', r" \1 ", s)
    return re.sub(r"\s+", " ", s).strip()


def trigrams(s):
    w = WORD_RE.findall(s.lower())
    return set(zip(w, w[1:], w[2:]))


def select_top_k(scores, sents, k):
    chosen, seen = [], set()
    for i in np.argsort(-scores):
        tri = trigrams(sents[i])
        if tri & seen:
            continue  # trigram blocking: lewati kalimat yang mengulang isi
        seen |= tri
        chosen.append(int(i))
        if len(chosen) == k:
            break
    return sorted(chosen)


@torch.no_grad()
def summarize(text, k):
    tok, model = load_model()
    sents = split_sentences(text)
    model_sents = [to_liputan6_style(s) for s in sents]
    ids, segs, cls_pos = [], [], []
    for i, s in enumerate(model_sents):
        t = tok.encode(s, add_special_tokens=False)[: MAX_LEN - 2]
        piece = [tok.cls_token_id] + t + [tok.sep_token_id]
        if len(ids) + len(piece) > MAX_LEN:
            break
        cls_pos.append(len(ids))
        ids += piece
        segs += [i % 2] * len(piece)
    n = len(cls_pos)
    logits = model(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long),
                   torch.tensor([segs]), torch.tensor([cls_pos]))[0]
    probs = torch.sigmoid(logits).numpy()
    chosen = select_top_k(probs, model_sents[:n], k) if n > k else list(range(n))
    return sents, probs, chosen, n



# ---------------------------------------------------------------------------
# Ambil artikel dari link (situs berita apa pun)
# ---------------------------------------------------------------------------
SAMPAH_RE = re.compile(
    r"^(baca juga|baca selengkapnya|simak juga|lihat juga|tonton juga|advertisement|scroll to continue|"
    r"artikel ini telah|dapatkan update|ikuti kami|follow|klik di sini|editor\s*:|penulis\s*:|sumber\s*:|"
    r"copyright|©|dilarang keras|dilarang mengambil|penerjemah\s*:|anda menyukai|apakah anda|pewarta\s*:|redaktur\s*:|halaman selanjutnya|selanjutnya\s*>|\(\w{2,4}/\w{2,4}\))", re.I)
DATELINE_RE = re.compile(
    r"^\s*(?:[A-Z][\w .]{0,30}?,?\s*)?(?:\([^)]{2,30}\)|(?:KOMPAS|Liputan6|CNN Indonesia|CNBC Indonesia|"
    r"detik\w*|Tempo|ANTARA|Tribun\w*|Okezone|Suara\.com|VIVA|merdeka\.com)[\w .]*?(?:,\s*[A-Z][\w ]{1,25}?)?)\s*[-–—:]+\s*", re.I)
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")


class _ParagrafParser(HTMLParser):
    """Cadangan tanpa library tambahan: ambil teks <p> (utamakan yang di dalam <article>) dan judul halaman."""
    LEWATI = {"script", "style", "noscript", "nav", "footer", "aside", "figure", "figcaption", "form", "button"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lewati = 0
        self.dalam_article = 0
        self.p = None
        self.par_article, self.par_lain = [], []
        self.judul_meta, self.judul_title, self.situs = "", "", ""
        self._di_title = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in self.LEWATI:
            self.lewati += 1
        elif tag == "article":
            self.dalam_article += 1
        elif tag == "p" and not self.lewati:
            self.p = []
        elif tag == "br" and self.p is not None:
            self.p.append(" ")
        elif tag == "title":
            self._di_title = True
        elif tag == "meta":
            prop = (a.get("property") or a.get("name") or "").lower()
            if prop == "og:title" and a.get("content"):
                self.judul_meta = a["content"]
            elif prop == "og:site_name" and a.get("content"):
                self.situs = a["content"]

    def handle_endtag(self, tag):
        if tag in self.LEWATI and self.lewati:
            self.lewati -= 1
        elif tag == "article" and self.dalam_article:
            self.dalam_article -= 1
        elif tag == "p" and self.p is not None:
            t = re.sub(r"\s+", " ", "".join(self.p)).strip()
            (self.par_article if self.dalam_article else self.par_lain).append(t)
            self.p = None
        elif tag == "title":
            self._di_title = False

    def handle_data(self, data):
        if self.p is not None and not self.lewati:
            self.p.append(data)
        elif self._di_title:
            self.judul_title += data


def _ekstrak(halaman, url):
    """Kembalikan (judul, situs, daftar paragraf). Pakai trafilatura bila ada, jika gagal pakai parser cadangan."""
    try:
        import trafilatura
        teks = trafilatura.extract(halaman, url=url, include_comments=False, include_tables=False,
                                   favor_precision=True, deduplicate=True) or ""
        meta = trafilatura.extract_metadata(halaman, default_url=url)
        paragraf = teks.splitlines()
        if sum(len(b.split()) for b in paragraf) >= 40:
            return ((meta.title or "") if meta else ""), ((meta.sitename or "") if meta else ""), paragraf
    except Exception:
        traceback.print_exc()   # tercatat di log Streamlit (Manage app)
    pp = _ParagrafParser()
    pp.feed(halaman)
    paragraf = pp.par_article if sum(len(b.split()) for b in pp.par_article) >= 40 else pp.par_lain + pp.par_article
    return (pp.judul_meta or pp.judul_title).strip(), pp.situs, paragraf


@st.cache_data(ttl=3600, show_spinner=False)
def ambil_artikel(url):
    """Kembalikan (judul, situs, teks). Melempar ValueError dengan pesan yang ramah bila gagal."""
    import requests

    url = url.strip()
    if not re.match(r"^https?://", url):
        url = "https://" + url
    try:
        r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "id-ID,id;q=0.9,en;q=0.5",
                                       "Accept": "text/html,application/xhtml+xml"}, timeout=20)
    except requests.RequestException as e:
        raise ValueError(f"Situs tidak bisa dihubungi dari server ({type(e).__name__}). "
                         "Salin teks beritanya secara manual.")
    if r.status_code in (401, 402, 403, 429, 451):
        raise ValueError(f"Situs menolak akses dari server aplikasi (kode {r.status_code}). "
                         "Coba situs lain, atau salin teks beritanya secara manual.")
    if r.status_code >= 400:
        raise ValueError(f"Halaman tidak ditemukan (kode {r.status_code}).")
    if not r.encoding or r.encoding.lower() == "iso-8859-1":
        r.encoding = r.apparent_encoding
    judul, situs, paragraf = _ekstrak(r.text, url)
    baris = [b.strip() for b in paragraf]
    baris = [b for b in baris if len(b.split()) >= 4 and not SAMPAH_RE.match(b)]
    teks = " ".join(baris)
    judul = judul.strip()
    if judul and teks.startswith(judul):
        teks = teks[len(judul):].strip()       # judul kadang ikut terbawa di awal teks
    teks = DATELINE_RE.sub("", teks, count=1)   # "Jakarta (ANTARA) -", "KOMPAS.com -", dst.
    if len(split_sentences(teks)) < 2:
        raise ValueError("Isi berita tidak terbaca dari halaman ini (mungkin butuh login, berbayar, "
                         "atau dimuat dengan JavaScript). Salin teks beritanya secara manual.")
    situs = situs or re.sub(r"^https?://(www\.)?([^/]+).*", r"\2", url)
    return judul, situs, teks


def proses_link():
    st.session_state.pop("sumber", None)
    st.session_state.pop("galat_link", None)
    url = st.session_state.get("url", "").strip()
    if not url:
        st.session_state.galat_link = "Masukkan link berita dulu."
        return
    try:
        judul, situs, teks = ambil_artikel(url)
    except ValueError as e:
        st.session_state.galat_link = str(e)
        return
    except Exception as e:
        traceback.print_exc()
        st.session_state.galat_link = (f"Gagal membaca halaman ini ({type(e).__name__}: {str(e)[:120]}). "
                                       "Salin teks beritanya secara manual.")
        return
    st.session_state.teks = teks
    st.session_state.sumber = (judul, situs, url)
    st.session_state.auto_ringkas = True


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------
CONTOH = (
    "Pemerintah Kota Surabaya mulai menerapkan sistem parkir elektronik di dua puluh ruas jalan utama pada Senin pagi. "
    "Kepala Dinas Perhubungan mengatakan sistem ini dipasang untuk mengurangi kebocoran retribusi parkir yang selama ini terjadi. "
    "Pengendara cukup menempelkan kartu uang elektronik pada mesin yang tersedia di setiap titik parkir. "
    "Pada hari pertama, sejumlah warga mengaku masih bingung karena belum memiliki kartu tersebut. "
    "Petugas parkir pun disiagakan untuk membantu pengendara selama masa uji coba satu bulan. "
    "Pemerintah kota menargetkan seluruh kawasan parkir di tepi jalan sudah memakai sistem elektronik pada akhir tahun depan."
)

st.markdown(
    '<div class="masthead"><span>Demo Penelitian · Deep Learning</span>'
    "<span>Teknik Informatika · Universitas Trunojoyo Madura</span></div>"
    '<div class="judul">Ringkasan Berita dengan IndoBERT</div>'
    '<div class="dek">Tempel teks berita atau masukkan link berita berbahasa Indonesia. Model menilai setiap kalimat, '
    "lalu memilih kalimat yang paling mewakili isi berita sebagai ringkasan.</div>",
    unsafe_allow_html=True,
)

if "teks" not in st.session_state:
    st.session_state.teks = ""

kiri, kanan = st.columns([1.05, 1], gap="large")

with kiri:
    st.markdown('<div class="kicker">Dari link berita</div>', unsafe_allow_html=True)
    u1, u2 = st.columns([3, 1.25])
    u1.text_input("Link berita", key="url", label_visibility="collapsed",
                  placeholder="https://... (Kompas, Detik, Liputan6, CNN Indonesia, dll.)")
    u2.button("Ambil & ringkas", width="stretch", on_click=proses_link)
    if st.session_state.get("galat_link"):
        st.warning(st.session_state.galat_link)
    sumber = st.session_state.get("sumber")
    if sumber and sumber[2]:
        st.markdown(f'<p class="catatan">Diambil dari <b>{html.escape(sumber[1] or "")}</b>: '
                    f'<a href="{html.escape(sumber[2])}" target="_blank">{html.escape(sumber[0] or sumber[2])}</a></p>',
                    unsafe_allow_html=True)

    st.markdown('<div class="kicker" style="margin-top:.6rem">Atau tempel teks berita</div>', unsafe_allow_html=True)
    st.text_area("Teks berita", key="teks", height=260, label_visibility="collapsed",
                 placeholder="Tempel teks berita di sini (minimal 3 kalimat)...")
    c1, c2, c3 = st.columns([1.2, 1, 1.4])
    k = c3.selectbox("Jumlah kalimat", [1, 2, 3, 4, 5], index=1)
    jalan = c1.button("Ringkas berita", type="primary", width="stretch")
    c2.button("Pakai contoh", width="stretch",
              on_click=lambda: st.session_state.update(teks=CONTOH, sumber=None, galat_link=None))
    jalan = jalan or st.session_state.pop("auto_ringkas", False)

with kanan:
    st.markdown('<div class="kicker">Ringkasan</div>', unsafe_allow_html=True)
    teks = st.session_state.teks
    if jalan and len(split_sentences(teks)) < 2:
        st.warning("Teksnya terlalu pendek. Masukkan berita dengan minimal 2 kalimat.")
        jalan = False
    if jalan:
        with st.spinner("Menilai setiap kalimat..."):
            st.session_state.hasil = (teks, k, *summarize(teks, k))
    hasil = st.session_state.get("hasil")
    if hasil and hasil[0] == teks:
        _, k_dipakai, sents, probs, chosen, n = hasil
        ringkas = " ".join(sents[i] for i in chosen)
        kata_asli, kata_ringkas = len(teks.split()), len(ringkas.split())
        st.markdown(f'<div class="ringkasan">{html.escape(ringkas)}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="statistik"><div><b>{len(sents)}</b><span>kalimat asli</span></div>'
            f"<div><b>{len(chosen)}</b><span>kalimat dipilih</span></div>"
            f"<div><b>{kata_ringkas / max(kata_asli, 1):.0%}</b><span>panjang ringkasan</span></div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<p class="catatan">Ringkasan akan muncul di sini. Klik <b>Pakai contoh</b> untuk mencoba.</p>',
                    unsafe_allow_html=True)

if hasil and hasil[0] == teks:
    st.markdown("### Bagaimana model memilih")
    st.markdown('<p class="catatan">Skor adalah peluang (0–1) sebuah kalimat masuk ringkasan. '
                "Kalimat yang dipilih ditandai merah. Bila dua kalimat isinya mirip, "
                "yang skornya lebih rendah dilewati (<i>trigram blocking</i>).</p>", unsafe_allow_html=True)
    rows = []
    for i, s in enumerate(sents):
        pilih = " pilih" if i in chosen else ""
        if i < n:
            p = float(probs[i])
            skor = f'{p:.3f}<div class="bar"><i style="width:{p * 100:.0f}%"></i></div>'
        else:
            skor = "di luar 512 token"
        rows.append(f'<div class="kal{pilih}"><span class="no">{i + 1:02d}</span>'
                    f'<span class="teks">{html.escape(s)}</span><span class="skor">{skor}</span></div>')
    st.markdown("".join(rows), unsafe_allow_html=True)

with st.expander("Tentang model"):
    st.markdown(
        """
**Model.** IndoBERT (`indobenchmark/indobert-base-p1`) di-*fine-tune* dengan format BERTSum: setiap kalimat
diberi token `[CLS]`, lalu lapisan linear memberi skor setiap kalimat. Dua kalimat teratas dipilih sebagai
ringkasan, dengan *trigram blocking*.

**Data.** Dataset Liputan6: 30.000 artikel latih, 1.000 validasi, dan 10.970 artikel uji.

**Hasil pada data uji (ROUGE F1).**

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Lead-3 | 0,3596 | 0,1970 | 0,2852 |
| TextRank | 0,3010 | 0,1390 | 0,2387 |
| IndoBERT + LexRank | 0,3629 | 0,1975 | 0,2944 |
| **IndoBERT fine-tuning (model ini)** | **0,3938** | **0,2181** | **0,3203** |

**Batasan.** Model dilatih dengan berita Liputan6, jadi hasil terbaik untuk teks berita.
Kalimat setelah 512 token pertama tidak dinilai. Ringkasan bersifat ekstraktif (kalimat diambil apa adanya),
jadi tetap periksa sumber aslinya.
"""
    )

st.markdown(
    '<div class="footer">Peringkasan Ekstraktif Berita Bahasa Indonesia Menggunakan IndoBERT · '
    'Model: <a href="https://huggingface.co/rexsais12/ringkasan-indobert">rexsais12/ringkasan-indobert</a> · '
    "Hanya untuk keperluan riset dan pendidikan.</div>",
    unsafe_allow_html=True,
)
