import difflib
import os
import re
import tempfile
from fpdf import FPDF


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

    orig_set = set(clean_text(l).lower() for l in orig_lines)

    for raw_line in new_lines:
        line = raw_line.strip()
        if not line:
            pdf.ln(2.5)
            continue

        cleaned = clean_text(line)
        plain_check = cleaned.lstrip("#-* ").strip().lower()
        is_changed = plain_check not in orig_set and not any(
            difflib.SequenceMatcher(None, plain_check, o).ratio() > 0.90
            for o in orig_set
        )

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

        if line.startswith("# "):
            title = line[2:].strip()
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 18)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 8, clean_text(title), align="C")
            pdf.ln(1)

        elif line.startswith("## "):
            heading = line[3:].strip().upper()
            pdf.ln(2)
            pdf.set_text_color(30, 58, 138)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.set_x(15)
            pdf.cell(pdf.epw, 6, clean_text(heading), ln=True)
            y = pdf.get_y()
            pdf.set_draw_color(148, 163, 184)
            pdf.line(15, y, 195, y)
            pdf.ln(2)

        elif line.startswith("### "):
            sub = line[4:].strip()
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 5.5, clean_text(sub))

        elif line.startswith("- ") or line.startswith("* "):
            bullet_text = line[2:].strip()
            pdf.set_text_color(30, 41, 59)
            pdf.set_font("Helvetica", "", 9.8)
            pdf.set_x(18)
            pdf.multi_cell(pdf.epw - 3, 5.2, clean_text(f"- {bullet_text}"))

        else:
            pdf.set_text_color(30, 41, 59)
            pdf.set_font("Helvetica", "", 10)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 5.5, clean_text(line))

    return bytes(pdf.output())


def generate_templated_cv_pdf(
    template: dict, style: str = "Modern Klasik", photo_bytes: bytes = None
) -> bytes:
    """
    Yapısal CV verisini (template dict) seçilen şablona göre
    ('Modern Klasik', 'Minimalist Teknik', 'Yönetici')
    profesyonel bir A4 PDF CV olarak üretir.
    Fotoğraf yüklendiyse sol üst köşeye (3:4 oran) yerleştirir ve
    tüm başlık/iletişim yazılarını fotoğrafın sağına kaydırır.
    """
    pdf = FPDF()
    margin = 14
    pdf.set_left_margin(margin)
    pdf.set_right_margin(margin)
    pdf.set_top_margin(12)
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()

    # Şablon Renk Paletleri (R, G, B)
    if style == "Minimalist Teknik":
        primary = (15, 23, 42)     # Koyu arduvaz
        accent = (37, 99, 235)     # Canlı mavi
        muted = (71, 85, 105)
        use_banner = False
        use_sidebar_stripe = False
    elif style == "Yönetici":
        primary = (30, 41, 59)     # Antrasit
        accent = (15, 118, 110)    # Kurumsal petrol yeşili
        muted = (71, 85, 105)
        use_banner = False
        use_sidebar_stripe = True
    else:  # Modern Klasik
        primary = (15, 23, 42)     # Lacivert
        accent = (30, 58, 138)     # Koyu mavi
        muted = (71, 85, 105)
        use_banner = True
        use_sidebar_stripe = False

    # İsteğe bağlı sol vurgu şeridi (Yönetici şablonu)
    if use_sidebar_stripe:
        pdf.set_fill_color(*accent)
        pdf.rect(0, 0, 5, 297, "F")

    # --- ÜST BAŞLIK (AD, UNVAN, İLETİŞİM) ---
    full_name = clean_text(template.get("full_name", "")).upper() or "AD SOYAD"
    title = clean_text(template.get("title", ""))

    contact_items = []
    for key in ("email", "phone", "location", "linkedin", "github"):
        val = str(template.get(key) or "").strip()
        if val:
            contact_items.append(clean_text(val))
    contact_line = "  |  ".join(contact_items)

    # Fotoğraf sol üstte olacağı için metin başlangıç noktasını (text_x) sağa kaydır
    photo_w = 21
    photo_h = 28
    photo_x = margin  # Sol üst köşe (margin = 14)
    if photo_bytes:
        text_x = margin + photo_w + 6  # Fotoğraf + 6mm boşluk
        header_w = (210 - margin) - text_x
    else:
        text_x = margin
        header_w = pdf.epw

    if use_banner:
        pdf.set_fill_color(*accent)
        pdf.rect(0, 0, 210, 38, "F")
        pdf.set_text_color(255, 255, 255)
        pdf.set_xy(text_x, 8)
        pdf.set_font("Helvetica", "B", 19)
        pdf.cell(
            header_w,
            8,
            full_name,
            ln=True,
            align="L" if photo_bytes else "C",
        )
        if title:
            pdf.set_font("Helvetica", "", 11)
            pdf.set_x(text_x)
            pdf.cell(
                header_w,
                6,
                title,
                ln=True,
                align="L" if photo_bytes else "C",
            )
        if contact_line:
            pdf.set_font("Helvetica", "", 8.8)
            pdf.set_x(text_x)
            pdf.multi_cell(
                header_w,
                5,
                contact_line,
                align="L" if photo_bytes else "C",
            )
        # İçeriğin banner ve fotoğrafın altından başlamasını garanti et
        pdf.set_y(43)
    else:
        pdf.set_text_color(*primary)
        pdf.set_font("Helvetica", "B", 20)
        pdf.set_xy(text_x, 12)
        pdf.cell(header_w, 9, full_name, ln=True, align="L")
        if title:
            pdf.set_text_color(*accent)
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_x(text_x)
            pdf.cell(header_w, 6, title, ln=True, align="L")
        if contact_line:
            pdf.set_text_color(*muted)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_x(text_x)
            pdf.multi_cell(header_w, 5, contact_line)
        pdf.ln(2)
        # Yazılar kısa olsa bile fotoğrafın (y=10 + 28 = 38) altında kalmaması için y=41 yap
        if photo_bytes and pdf.get_y() < 41:
            pdf.set_y(41)
        y = pdf.get_y()
        pdf.set_draw_color(*accent)
        pdf.set_line_width(0.6)
        pdf.line(margin, y, 210 - margin, y)
        pdf.set_line_width(0.2)
        pdf.ln(4)

    # --- STANDART 3:4 VESİKALIK FOTOĞRAF (Sol Üst Köşe) ---
    if photo_bytes:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(photo_bytes)
            tmp_path = tmp.name
        try:
            photo_y = 5 if use_banner else 10
            pdf.image(tmp_path, x=photo_x, y=photo_y, w=photo_w, h=photo_h)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _section_header(sec_title: str):
        pdf.ln(2)
        pdf.set_x(margin)
        pdf.set_text_color(*accent)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(pdf.epw, 6, clean_text(sec_title.upper()), ln=True)
        y_pos = pdf.get_y()
        pdf.set_draw_color(203, 213, 225)
        pdf.line(margin, y_pos, 210 - margin, y_pos)
        pdf.ln(2)

    # --- ÖZET ---
    summary = str(template.get("summary") or "").strip()
    if summary:
        _section_header("Ozet")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 9.8)
        pdf.set_x(margin)
        pdf.multi_cell(pdf.epw, 5.2, clean_text(summary))
        pdf.ln(1)

    # --- DENEYİM ---
    experiences = template.get("experience") or []
    valid_exp = [
        e
        for e in experiences
        if isinstance(e, dict) and (e.get("role") or e.get("company"))
    ]
    if valid_exp:
        _section_header("Deneyim")
        for exp in valid_exp:
            role = clean_text(exp.get("role", ""))
            company = clean_text(exp.get("company", ""))
            dates = clean_text(exp.get("dates", ""))
            header_left = (
                f"{role} - {company}" if (role and company) else (role or company)
            )

            pdf.set_x(margin)
            pdf.set_text_color(*primary)
            pdf.set_font("Helvetica", "B", 10.2)
            if dates:
                pdf.cell(pdf.epw * 0.72, 5.5, header_left)
                pdf.set_text_color(*muted)
                pdf.set_font("Helvetica", "I", 9.2)
                pdf.cell(pdf.epw * 0.28, 5.5, dates, ln=True, align="R")
            else:
                pdf.cell(pdf.epw, 5.5, header_left, ln=True)

            bullets = str(exp.get("bullets") or "").splitlines()
            pdf.set_text_color(30, 41, 59)
            pdf.set_font("Helvetica", "", 9.5)
            for b in bullets:
                b_clean = b.strip().lstrip("-*• ").strip()
                if b_clean:
                    pdf.set_x(margin + 3)
                    pdf.multi_cell(pdf.epw - 3, 5, clean_text(f"- {b_clean}"))
            pdf.ln(2)

    # --- EĞİTİM ---
    educations = template.get("education") or []
    valid_edu = [
        ed
        for ed in educations
        if isinstance(ed, dict) and (ed.get("school") or ed.get("degree"))
    ]
    if valid_edu:
        _section_header("Egitim")
        for ed in valid_edu:
            degree = clean_text(ed.get("degree", ""))
            school = clean_text(ed.get("school", ""))
            dates = clean_text(ed.get("dates", ""))
            details = clean_text(ed.get("details", ""))

            pdf.set_x(margin)
            pdf.set_text_color(*primary)
            pdf.set_font("Helvetica", "B", 10)
            left_text = f"{school}" if school else degree
            if dates:
                pdf.cell(pdf.epw * 0.72, 5.2, left_text)
                pdf.set_text_color(*muted)
                pdf.set_font("Helvetica", "I", 9.2)
                pdf.cell(pdf.epw * 0.28, 5.2, dates, ln=True, align="R")
            else:
                pdf.cell(pdf.epw, 5.2, left_text, ln=True)

            if degree and school:
                pdf.set_x(margin)
                pdf.set_text_color(30, 41, 59)
                pdf.set_font("Helvetica", "", 9.5)
                pdf.multi_cell(pdf.epw, 5, degree)
            if details:
                pdf.set_x(margin)
                pdf.set_text_color(*muted)
                pdf.set_font("Helvetica", "I", 9.2)
                pdf.multi_cell(pdf.epw, 4.8, details)
            pdf.ln(1.5)

    # --- PROJELER ---
    projects = template.get("projects") or []
    valid_proj = [p for p in projects if isinstance(p, dict) and p.get("name")]
    if valid_proj:
        _section_header("Projeler")
        for proj in valid_proj:
            name = clean_text(proj.get("name", ""))
            tech = clean_text(proj.get("tech", ""))
            desc = clean_text(proj.get("description", ""))

            pdf.set_x(margin)
            pdf.set_text_color(*primary)
            pdf.set_font("Helvetica", "B", 10)
            proj_title = f"{name}  ({tech})" if tech else name
            pdf.multi_cell(pdf.epw, 5.2, proj_title)
            if desc:
                pdf.set_x(margin + 3)
                pdf.set_text_color(30, 41, 59)
                pdf.set_font("Helvetica", "", 9.5)
                pdf.multi_cell(pdf.epw - 3, 5, clean_text(f"- {desc}"))
            pdf.ln(1.5)

    # --- YETKİNLİKLER ---
    skills = str(template.get("skills") or "").strip()
    if skills:
        _section_header("Yetkinlikler")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 9.6)
        pdf.set_x(margin)
        pdf.multi_cell(pdf.epw, 5.2, clean_text(skills))
        pdf.ln(1)

    # --- SERTİFİKALAR ---
    certs = str(template.get("certificates") or "").strip()
    if certs:
        _section_header("Sertifikalar ve Egitimler")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 9.5)
        for c_line in certs.splitlines():
            c_clean = c_line.strip().lstrip("-*• ").strip()
            if c_clean:
                pdf.set_x(margin + 3)
                pdf.multi_cell(pdf.epw - 3, 5, clean_text(f"- {c_clean}"))

    return bytes(pdf.output())
