import re
from fpdf import FPDF
import difflib


def generate_diff_cv_pdf(original_text: str, edited_text: str) -> bytes:
    """
    Orijinal CV metni ile düzenlenmiş CV metnini karşılaştırır;
    aynı kalan kısımları koyu renkte, yeni eklenen veya değişen satırları
    ise KIRMIZI renkte gösteren bir PDF üretir.
    """
    pdf = FPDF()
    pdf.set_left_margin(15)
    pdf.set_right_margin(15)
    pdf.set_top_margin(14)
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Üst Bilgi Notu
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_x(15)
    pdf.cell(
        pdf.epw,
        7,
        clean_text("ATS CV Degisiklik Raporu (Track Changes)"),
        ln=True,
    )
    pdf.set_text_color(185, 28, 28)  # Kırmızı
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.set_x(15)
    pdf.multi_cell(
        pdf.epw,
        5,
        clean_text(
            "Not: Kirmizi renkli satirlar yapay zeka veya tarafinizca yeni eklenen / "
            "guclendirilen kisimlari gosterir."
        ),
    )
    pdf.ln(3)

    orig_lines = [l.strip() for l in (original_text or "").splitlines() if l.strip()]
    new_lines = (edited_text or "").splitlines()

    # Orijinal satırları hızlı karşılaştırma için set haline getir
    orig_set = set(clean_text(l).lower() for l in orig_lines)

    for raw_line in new_lines:
        line = raw_line.strip()
        if not line:
            pdf.ln(2.5)
            continue

        cleaned = clean_text(line)
        # Markdown işaretlerini temizleyip orijinalde birebir var mı kontrol et
        plain_check = cleaned.lstrip("#-* ").strip().lower()
        is_changed = plain_check not in orig_set and not any(
            difflib.SequenceMatcher(None, plain_check, o).ratio() > 0.90
            for o in orig_set
        )

        # Renk seçimi: Değiştiyse Kırmızı, aynıysa Koyu Gri/Lacivert
        if is_changed:
            pdf.set_text_color(220, 38, 38)  # Canlı Kırmızı
        else:
            pdf.set_text_color(30, 41, 59)  # Normal Koyu Renk

        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 8, clean_text(line[2:].strip()))
            pdf.ln(1)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.set_x(15)
            pdf.cell(pdf.epw, 6, clean_text(line[3:].strip().upper()), ln=True)
            y = pdf.get_y()
            pdf.set_draw_color(148, 163, 184)
            pdf.line(15, y, 195, y)
            pdf.ln(2)
        elif line.startswith("- ") or line.startswith("* "):
            pdf.set_font("Helvetica", "", 9.8)
            pdf.set_x(18)
            pdf.multi_cell(pdf.epw - 3, 5.2, clean_text(f"- {line[2:].strip()}"))
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 5.5, cleaned)

    return bytes(pdf.output())



def _break_long_words(text: str, max_len: int = 55) -> str:
    """FPDF'nin satır kıramayıp hata vermemesi için boşluksuz çok uzun kelimeleri/linkleri böler."""
    def _splitter(match):
        word = match.group(0)
        return " ".join(
            word[i : i + max_len] for i in range(0, len(word), max_len)
        )

    return re.sub(rf"\S{{{max_len + 1},}}", _splitter, text)


def clean_text(text) -> str:
    """
    Standart PDF fontlarında (Helvetica) Türkçe karakter veya tip hatası almamak için
    veriyi string'e çevirir, özel karakterleri Latin karşılıklarına dönüştürür
    ve çok uzun kesintisiz kelimeleri böler.
    """
    if text is None:
        return ""
    text = str(text)
    if not text:
        return ""

    replacements = {
        "ğ": "g",
        "Ğ": "G",
        "ü": "u",
        "Ü": "U",
        "ş": "s",
        "Ş": "S",
        "ı": "i",
        "İ": "I",
        "ö": "o",
        "Ö": "O",
        "ç": "c",
        "Ç": "C",
        "—": "-",
        "–": "-",
        "’": "'",
        "“": '"',
        "”": '"',
        "•": "-",
        "…": "...",
    }
    for tr_char, en_char in replacements.items():
        text = text.replace(tr_char, en_char)

    text = text.encode("latin-1", "replace").decode("latin-1")
    return _break_long_words(text)


def generate_pdf_report(
    final_score: int,
    rule_score: int,
    verdict: str,
    rule_result: dict,
    ai_result: dict = None,
) -> bytes:
    """Analiz sonuçlarını kapsamlı bir IK ve ATS PDF raporuna dönüştürür."""
    pdf = FPDF()
    pdf.set_left_margin(12)
    pdf.set_right_margin(12)
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # --- BAŞLIK ---
    pdf.set_fill_color(15, 23, 42)  # Koyu lacivert banner
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(12, 9)
    pdf.cell(pdf.epw, 8, clean_text("Akilli ATS CV Analiz Raporu"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(12)
    pdf.cell(
        pdf.epw,
        6,
        clean_text("Kural Tabanli + Kidemli IK Yapay Zeka Degerlendirmesi"),
        ln=True,
    )

    # --- SKOR ÖZETİ ---
    pdf.ln(14)
    pdf.set_x(12)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(pdf.epw, 8, clean_text("1. Genel Skor Ozeti"), ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_x(12)
    pdf.cell(
        pdf.epw,
        7,
        clean_text(
            f"Genel ATS Skoru: {final_score} / 100   |   "
            f"Kural Skoru: {rule_score} / 100   |   "
            f"Durum: {verdict}"
        ),
        ln=True,
    )
    pdf.ln(3)

    # --- KURAL TABANLI KONTROLLER ---
    pdf.set_x(12)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(pdf.epw, 8, clean_text("2. Kural Tabanli ATS Kontrolleri"), ln=True)
    pdf.set_font("Helvetica", "", 10)

    c = rule_result.get("contact", {})
    f = rule_result.get("format", {})
    s = rule_result.get("sections", {})

    pdf.set_x(12)
    pdf.multi_cell(
        pdf.epw,
        6,
        clean_text(
            f"- E-posta: {'Var' if c.get('email') else 'Eksik'}  |  "
            f"Telefon: {'Var' if c.get('phone') else 'Eksik'}  |  "
            f"LinkedIn: {'Var' if c.get('linkedin') else 'Eksik'}  |  "
            f"GitHub: {'Var' if c.get('github') else 'Eksik'}"
        ),
    )
    pdf.set_x(12)
    pdf.multi_cell(
        pdf.epw,
        6,
        clean_text(
            f"- Kelime Sayisi: {f.get('word_count', 0)} (Ideal: 150-950)  |  "
            f"Sayfa Sayisi: {f.get('page_count', 0)} (Ideal: 1-2)"
        ),
    )
    if s.get("found"):
        pdf.set_x(12)
        pdf.multi_cell(
            pdf.epw,
            6,
            clean_text(f"- Bulunan Bolumler: {', '.join(s['found'])}"),
        )
    if s.get("missing"):
        pdf.set_x(12)
        pdf.multi_cell(
            pdf.epw,
            6,
            clean_text(f"- Eksik Bolumler: {', '.join(s['missing'])}"),
        )
    pdf.ln(3)

    # --- YAPAY ZEKA YORUMU (Varsa) ---
    if ai_result and ai_result.get("success"):
        data = ai_result.get("data", {})

        pdf.set_x(12)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(
            pdf.epw,
            8,
            clean_text("3. Kidemli IK Uzmani Degerlendirmesi"),
            ln=True,
        )

        # İlk 6 Saniye İzlenimi
        first_imp = data.get("first_impression_6sec")
        if first_imp:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(
                pdf.epw, 7, clean_text("Ilk 6 Saniye Izlenimi:"), ln=True
            )
            pdf.set_font("Helvetica", "", 10)
            pdf.set_x(12)
            pdf.multi_cell(pdf.epw, 6, clean_text(first_imp))
            pdf.ln(2)

        # Genel Değerlendirme
        pdf.set_x(12)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(pdf.epw, 7, clean_text("Genel Degerlendirme:"), ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_x(12)
        pdf.multi_cell(pdf.epw, 6, clean_text(data.get("summary", "")))
        pdf.ln(2)

        # Kategori Bazlı Puanlar
        cat_scores = data.get("category_scores", {})
        if isinstance(cat_scores, dict) and cat_scores:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(
                pdf.epw, 7, clean_text("Kategori Bazli IK Puanlari:"), ln=True
            )
            pdf.set_font("Helvetica", "", 10)
            pdf.set_x(12)
            pdf.multi_cell(
                pdf.epw,
                6,
                clean_text(
                    f"- Rol / Teknik Uyum: {cat_scores.get('role_fit', 0)}/100  |  "
                    f"Olculebilir Etki: {cat_scores.get('impact_metrics', 0)}/100\n"
                    f"- ATS Okunabilirligi: {cat_scores.get('ats_readability', 0)}/100  |  "
                    f"Akis ve Tutarlilik: {cat_scores.get('clarity_structure', 0)}/100"
                ),
            )
            pdf.ln(2)

        # Kırmızı Bayraklar
        red_flags = data.get("red_flags", [])
        if isinstance(red_flags, list) and red_flags:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Kirmizi Bayraklar ve Riskler:"),
                ln=True,
            )
            pdf.set_font("Helvetica", "", 10)
            for flag in red_flags:
                pdf.set_x(12)
                pdf.multi_cell(pdf.epw, 6, clean_text(f"- {flag}"))
            pdf.ln(2)

        # Eksik Yetkinlikler
        missing_skills = data.get("missing_skills", [])
        if isinstance(missing_skills, list) and missing_skills:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(
                pdf.epw, 7, clean_text("Eksik Kritik Yetkinlikler:"), ln=True
            )
            pdf.set_font("Helvetica", "", 10)
            for skill in missing_skills:
                pdf.set_x(12)
                pdf.multi_cell(pdf.epw, 6, clean_text(f"- {skill}"))
            pdf.ln(2)

        # Anahtar Kelime Köprüsü
        kw_bridge = data.get("keyword_bridge", [])
        if isinstance(kw_bridge, list) and kw_bridge:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Eksik Anahtar Kelime Koprusu:"),
                ln=True,
            )
            pdf.set_font("Helvetica", "", 10)
            for item in kw_bridge:
                if not isinstance(item, dict):
                    continue
                pdf.set_x(12)
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    clean_text(
                        f"- {item.get('keyword', '')} ({item.get('where_to_add', '')}): "
                        f"{item.get('example_sentence', '')}"
                    ),
                )
            pdf.ln(2)

        # Cümle Güçlendirme Önerileri
        improvements = data.get("bullet_improvements", [])
        if isinstance(improvements, list) and improvements:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Guclendirilebilecek Cumleler:"),
                ln=True,
            )
            pdf.set_font("Helvetica", "", 10)
            for item in improvements:
                if not isinstance(item, dict):
                    continue
                pdf.set_x(12)
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    clean_text(f"Mevcut: {item.get('original', '')}"),
                )
                pdf.set_x(12)
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    clean_text(f"Onerilen: {item.get('improved', '')}"),
                )
                pdf.ln(2)

        # Mülakat Soruları Simülasyonu
        questions = data.get("interview_questions", [])
        if isinstance(questions, list) and questions:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Mulakatta Sorulmasi Muhtemel Sorular:"),
                ln=True,
            )
            pdf.set_font("Helvetica", "", 10)
            for idx, q in enumerate(questions, 1):
                if not isinstance(q, dict):
                    continue
                pdf.set_x(12)
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    clean_text(
                        f"{idx}. Soru: {q.get('question', '')}\n"
                        f"   Neden soruluyor: {q.get('why_asked', '')}"
                    ),
                )
                pdf.ln(1)
            pdf.ln(1)

        # Acil Aksiyon Planı
        action_plan = data.get("action_plan", [])
        if isinstance(action_plan, list) and action_plan:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(pdf.epw, 7, clean_text("Acil Aksiyon Plani:"), ln=True)
            pdf.set_font("Helvetica", "", 10)
            for i, step in enumerate(action_plan, 1):
                pdf.set_x(12)
                pdf.multi_cell(pdf.epw, 6, clean_text(f"{i}. {step}"))

    return bytes(pdf.output())
def generate_clean_cv_pdf(cv_markdown_text: str) -> bytes:
    """
    Canlı editörden gelen ATS uyumlu CV metnini sade, tek sütunlu
    ve profesyonel bir başvuru CV'si (PDF) olarak üretir.
    """
    pdf = FPDF()
    pdf.set_left_margin(15)
    pdf.set_right_margin(15)
    pdf.set_top_margin(14)
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    lines = (cv_markdown_text or "").splitlines()
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            pdf.ln(2.5)
            continue

        # Ana başlık (# AD SOYAD)
        if line.startswith("# "):
            title = line[2:].strip()
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 18)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 8, clean_text(title), align="C")
            pdf.ln(1)

        # Bölüm başlığı (## DENEYİM vb.)
        elif line.startswith("## "):
            heading = line[3:].strip().upper()
            pdf.ln(2)
            pdf.set_text_color(30, 58, 138)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.set_x(15)
            pdf.cell(pdf.epw, 6, clean_text(heading), ln=True)
            # İnce ayırıcı çizgi
            y = pdf.get_y()
            pdf.set_draw_color(148, 163, 184)
            pdf.line(15, y, 195, y)
            pdf.ln(2)

        # Alt başlık (### Pozisyon / Şirket)
        elif line.startswith("### "):
            sub = line[4:].strip()
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 5.5, clean_text(sub))

        # Madde işareti (- veya *)
        elif line.startswith("- ") or line.startswith("* "):
            bullet_text = line[2:].strip()
            pdf.set_text_color(30, 41, 59)
            pdf.set_font("Helvetica", "", 9.8)
            pdf.set_x(18)
            pdf.multi_cell(pdf.epw - 3, 5.2, clean_text(f"- {bullet_text}"))

        # Normal satır (İletişim satırı, özet vb.)
        else:
            pdf.set_text_color(30, 41, 59)
            pdf.set_font("Helvetica", "", 10)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 5.5, clean_text(line))

    return bytes(pdf.output())
