# SoftLoRa-LLM: Elektronik Harp Karıştırması Altında Fiziksel-LLR + Yerel LLM Taktik LoRa Mesaj Kurtarıcı

**SoftLoRa-LLM**, elektronik harp (EH) karıştırması (darbeli baraj, frekans taramalı chirp ve çoklu ton karıştırma) altında klasik LoRa alıcılarının CRC-16 hatası vererek **çöktüğü (<%20 paket kurtarma)** koşullarda, fiziksel katmandan çıkan **yumuşak olasılık dağılımlarını (Soft-LLR / bayt log-olasılıkları)** yerel bir açık kaynak dil modeliyle (`Qwen2.5-0.5B-Instruct`) birleştirerek taktik mesajları yüksek doğrulukla kurtaran **%100 çevrimdışı, 0 TL yazılım tabanlı** bir araştırma prototipidir.

> **Kritik Güvenlik Garantisi (Anti-Halüsinasyon Sayısal Kalkanı):**
> Dil modelleri kelimeleri bağlamdan kurtarabilir ancak **koordinatları, frekansları veya birim sayılarını asla uydurmamalıdır**. SoftLoRa-LLM yalnızca **CRC-16-CCITT** ile matematiksel olarak doğrulanan paketlerde tüm rakamları onaylar; CRC doğrulanamadığında ise fiziksel RF belirsizliği taşıyan her rakam/koordinat pozisyonunu otomatik olarak `?` / `[BELIRSIZ]` şeklinde maskeler. Sonuç: **%0.00 sessiz sayısal/koordinat halüsinasyonu.**

---

## Sistem Mimarisi

```text
Taktik Mesaj (ASCII)
   │
   ▼
[lora_phy.py] LoRa CSS Modülatör (SF=7, BW=125 kHz, CR=4/7 Hamming(7,4), Gray, Interleaver, CRC-16-CCITT)
   │
   ▼
[jammer.py]   Dijital EH Kanalı (AWGN + %55 Darbeli Baraj + %35 Taramalı Chirp + %10 Çoklu Ton CW)
   │
   ▼
[lora_phy.py] Yumuşak Demodülatör (De-chirp FFT → Ricean Log-Posterior → De-Gray LLR → MAP Hamming → (L, 256) byte_log_probs)
   │
   ▼
[llm_kurtarici.py] SoftLoRa-LLM Dekoderi:
   1. Yüksek entropili (karıştırılmış) baytlarda RF en olası top-K ASCII adayları seçilir.
   2. Ortak Bayesyen Işın Araması (Beam Search):
        score(metin) = Σ_i log P_RF(byte_i | IQ) + α · log P_LLM(metin)
   3. Sınırlı CRC-16-CCITT Sertifikasyonu (kalıntı belirsiz rakam/baytların matematiksel onayı).
   4. Fiziksel-RF Anti-Halüsinasyon Kalkanı (CRC onaylı değilse belirsiz rakamlar '?' / [BELIRSIZ] maskelenir).
```

---

## Kurulum ve Kullanım (0 TL — Yalnızca PC)

Hiçbir RF donanımı veya harici ücretli API gerektirmez. Tüm simülasyon ve yerel LLM çıkarımı doğrudan bilgisayarınızda (CUDA GPU veya CPU) çalışır.

```powershell
cd softlora-llm
# Mevcut Python 3.12 sanal ortamını kullanın (veya uv venv --python 3.12 .venv && uv pip install -r requirements.txt)
.venv\Scripts\python.exe test_phy.py
```

### 1. İnteraktif / Tek Mesajlık Türkçe Demo (`demo.py`)

```powershell
# Tek mesajla anında test (varsayılan JSR=9.0 dB, karışık EH karıştırma):
.venv\Scripts\python.exe demo.py --mesaj "BOLGE KARTAL 39.9208K 32.8541D IKI IHA YAKLASIYOR DESTEK LAZIM" --jsr 9

# İnteraktif CLI modu (istediğiniz Türkçe/İngilizce mesajı yazın):
.venv\Scripts\python.exe demo.py

# İsteğe bağlı daha büyük yerel model:
.venv\Scripts\python.exe demo.py --mesaj "SEKTOR ALFA 37.0662K 37.3833D SAAT 14:35 4 EKIP YONLENDIRILDI" --jsr 8.5 --model Qwen/Qwen2.5-1.5B-Instruct
```

### 2. Tam Deneysel Benchmark (`deney.py`)

50 taktik mesaj (35 Türkçe + 15 İngilizce, koordinat/frekans/saat/birlik sayısı içeren) üzerinde çoklu JSR taraması yapar; `sonuclar/rapor.txt` ve `sonuclar/kurtarma_grafigi.png` dosyalarını üretir:

```powershell
.venv\Scripts\python.exe deney.py
```

---

## Deneysel Benchmark Sonuçları (`N = 50` Taktik Mesaj, `SNR = 6.0 dB`, Karışık EH)

| EH Karıştırma JSR (dB) | Klasik Hard LoRa Tam Kurtarma | Hard + LLM (Soft-RF Yok) | **SoftLoRa-LLM (Bizim Yöntem)** | CER (Klasik / Hard+LLM / SoftLoRa) | SoftLoRa CRC-16 Onay | Sessiz Rakam Halüsinasyonu (Hard+LLM / **SoftLoRa**) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **6.0 dB** | %90.0 | %90.0 | **%100.0** | %0.3 / %1.1 / **%0.0** | %100.0 | %1.69 / **%0.00** |
| **7.5 dB** | %50.0 | %50.0 | **%98.0** | %2.0 / %4.4 / **%0.5** | %98.0 | %13.56 / **%0.00** |
| **8.5 dB (*)** | **%4.0** | %4.0 | **%88.0** | %7.6 / %11.4 / **%3.4** | **%88.0** | %35.47 / **%0.00** |
| **9.0 dB** | **%2.0** | %2.0 | **%76.0** | %10.3 / %14.0 / **%7.1** | **%76.0** | %38.14 / **%0.00** |
| **10.5 dB** | %0.0 | %0.0 | **%10.0** | %22.4 / %28.2 / %31.3* | %10.0 | %54.12 / **%0.00** |

`(*)` Birincil kalibre EH karıştırma noktası (Klasik Hard LoRa <%20). JSR = 10.5 dB seviyesindeki SoftLoRa CER değeri, kalkanın güvenli olarak `?` ile maskelediği aşırı bozuk koordinat/sayı karakterlerini de içerir (sessiz yanlış rakam = %0.00).

> **Temel Bulgular:**
> - Klasik LoRa alıcısı **JSR = 8.5 dB** karıştırmada **%4.0** paket kurtarmaya çökerken, **SoftLoRa-LLM %88.0** tam mesaj kurtarma (22× artış) ve **%100 CRC-16 onay kesinliği** sağlar.
> - Yalnızca bozuk metni alan **Hard + LLM** baz modeli **%4.0** kurtarmada kalır ve koordinat/sayıların **%35.47**'sinde sessizce yanlış rakam uydurur.
> - **SoftLoRa-LLM**, fiziksel RF entropisi + interleaver blok SNR + CRC-16 kalkanı sayesinde **tüm JSR seviyelerinde %0.00 sessiz sayısal halüsinasyon** elde eder.

Grafik ve detaylı rapor: `sonuclar/kurtarma_grafigi.png` ve `sonuclar/rapor.txt`.

---

## Proje Dosya Yapısı

- `lora_phy.py` — Matematiksel LoRa CSS fiziksel katman (SF=7, CR=4/7 Hamming(7,4), Gray, diyagonal interleaver, CRC-16-CCITT, tam MAP yumuşak bayt olasılıkları).
- `jammer.py` — Çevrimdışı dijital EH karıştırıcılar (darbeli baraj, taramalı chirp, çoklu ton CW, karışık EH + AWGN).
- `veri.py` — 50 gerçekçi taktik/sivil savunma mesajı (35 TR + 15 EN) ve sayısal/koordinat maskesi.
- `llm_kurtarici.py` — Üç dekoder (`decode_classical_hard`, `decode_hard_llm`, `decode_softlora_llm`) + Anti-Halüsinasyon Kalkanı.
- `deney.py` — Çoklu JSR doğrulama/benchmark betiği, rapor ve grafik üretici.
- `demo.py` — İnteraktif Türkçe komut satırı demosu.
- `test_phy.py` — Fiziksel katman doğrulama ve kalibrasyon test paketi.

---

## Yasal Uyarı (EU868 / BTK Mevzuatı)

Bu proje **%100 çevrimdışı temel bant (baseband) dijital sinyal işleme simülasyonudur**; hiçbir radyo frekansı (RF) yayını veya aktif karıştırma yapmaz.

Gerçek donanımla test yapılması durumunda:
- Türkiye'de **BTK / EU868 ISM bandı** (868.0–868.6 MHz) lisanssız kullanım limitlerine (maksimum **25 mW / +14 dBm ERP**, **≤%1 görev döngüsü / duty cycle**) uyulması zorunludur.
- Herhangi bir RF bandında açık havada kasıtlı karıştırma (**jamming**) yapmak **kesinlikle yasaktır ve suçtur**. Gerçek donanım ile EH testleri yalnızca **koaksiyel kablo + RF zayıflatıcı (attenuator) + kapalı RF birleştirici (combiner)** veya **Faraday kafesi** içinde, dış ortama sıfır emisyonla yapılmalıdır.

---

## İsteğe Bağlı Canlı Donanım Yükseltme Yolu (~2.050 TL)

Yazılım prototipi aynı `demodulate_soft(iq)` arayüzü üzerinden gerçek SDR IQ kayıtlarını okuyacak şekilde tasarlanmıştır. İleride kablolu laboratuvar testine geçmek için düşük maliyetli donanım listesi:

| Bileşen | Amaç | Yaklaşık Maliyet |
| :--- | :--- | :---: |
| **RTL-SDR Blog V4 (veya V3) USB Dongle** | 868 MHz LoRa temel bant IQ kaydı (yalnızca alıcı) | ~1.350 TL |
| **LilyGO / Heltec ESP32-LoRa (SX1262/SX1276)** | EU868 yasal düşük güç (+14 dBm) LoRa verici düğümü | ~550 TL |
| **SMA 30 dB RF Zayıflatıcı + Koaksiyel Kablo** | Antensiz, sıfır emisyonlu kapalı masaüstü test hattı | ~150 TL |
| **Toplam** | **Kapalı laboratuvar canlı IQ test düzeneği** | **~2.050 TL** |
