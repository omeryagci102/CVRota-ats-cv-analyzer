import difflib
import io
import os
import re
import tempfile
import unicodedata
from fpdf import FPDF

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None


def _detect_image_suffix(data: bytes) -> str:
    """Görsel bayt başlığından doğru dosya uzantısını belirler."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def prepare_cv_photo_bytes(
    photo_bytes: bytes,
    output_size: tuple[int, int] = (450, 600),
    focus_y: float = 0.25,
) -> bytes:
    """
    Yüklenen fotoğrafı esnetmeden otomatik 3:4 vesikalık oranına (450x600 px) kırpar.
    - EXIF yön bilgisini düzeltir (telefondan yan gelen fotoğrafları döndürür).
    - Şeffaf PNG arka planlarını temiz beyaz yapar.
    - focus_y (0.0=üst/baş, 0.5=orta, 1.0=alt) ile dikey kadrajı korur.
    Pillow yüklü değilse veya veri işlenemezse orijinal baytları döndürür.
    """
    if not photo_bytes or Image is None or ImageOps is None:
        return photo_bytes

    try:
        with Image.open(io.BytesIO(photo_bytes)) as img:
            orig_format = img.format
            transposed = ImageOps.exif_transpose(img)

            # Zaten tam hedef boyutta, RGB ve yön düzeltmesi gerekmiyorsa tekrar sıkıştırma
            if (
                transposed is img
                and img.size == output_size
                and img.mode == "RGB"
                and orig_format in ("JPEG", "PNG")
            ):
                return photo_bytes

            img = transposed
            if img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                img = bg
            else:
                img = img.convert("RGB")

            clamped_y = max(0.0, min(1.0, float(focus_y)))
            resample_filter = getattr(Image, "Resampling", Image).LANCZOS
            cropped = ImageOps.fit(
                img,
                output_size,
                method=resample_filter,
                centering=(0.5, clamped_y),
            )

            out = io.BytesIO()
            cropped.save(out, format="JPEG", quality=92, optimize=True)
            return out.getvalue()
    except Exception:
        return photo_bytes


def _setup_unicode_font(pdf: FPDF) -> tuple[str, bool]:
    """
    Türkçe karakter destekli Unicode TTF fontu arar ve PDF'e yükler.
    Öncelik sırası:
      1. Proje içi fonts/ klasörü
      2. Linux / Streamlit Cloud sistem fontları (packages.txt: fonts-liberation)
      3. Windows yerel fontları (Arial, Calibri)
      4. macOS yerel fontları
    Hiçbiri bulunamazsa uygulamanın çökmemesi için Helvetica'ya döner.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fonts_dir = os.path.join(base_dir, "fonts")

    candidates = [
        # 1. Proje içi fonts/ klasörü
        (
            os.path.join(fonts_dir, "LiberationSans-Regular.ttf"),
            os.path.join(fonts_dir, "LiberationSans-Bold.ttf"),
            os.path.join(fonts_dir, "LiberationSans-Italic.ttf"),
            os.path.join(fonts_dir, "LiberationSans-BoldItalic.ttf"),
        ),
        (
            os.path.join(fonts_dir, "DejaVuSans.ttf"),
            os.path.join(fonts_dir, "DejaVuSans-Bold.ttf"),
            os.path.join(fonts_dir, "DejaVuSans-Oblique.ttf"),
            os.path.join(fonts_dir, "DejaVuSans-BoldOblique.ttf"),
        ),
        (
            os.path.join(fonts_dir, "NotoSans-Regular.ttf"),
            os.path.join(fonts_dir, "NotoSans-Bold.ttf"),
            os.path.join(fonts_dir, "NotoSans-Italic.ttf"),
            os.path.join(fonts_dir, "NotoSans-BoldItalic.ttf"),
        ),
        # 2. Linux / Streamlit Cloud sistem fontları
        (
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
        ),
        (
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-BoldItalic.ttf",
        ),
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
        ),
        (
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-BoldItalic.ttf",
        ),
        (
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansOblique.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBoldOblique.ttf",
        ),
        # 3. Windows yerel fontları
        (
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\ariali.ttf",
            r"C:\Windows\Fonts\arialbi.ttf",
        ),
        (
            r"C:\Windows\Fonts\calibri.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            r"C:\Windows\Fonts\calibrii.ttf",
            r"C:\Windows\Fonts\calibriz.ttf",
        ),
        # 4. macOS yerel fontları
        (
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
        ),
    ]

    for idx, (regular, bold, italic, bold_italic) in enumerate(candidates):
        if not os.path.exists(regular):
            continue
        bold_file = bold if (bold and os.path.exists(bold)) else regular
        italic_file = italic if (italic and os.path.exists(italic)) else regular
        bi_file = (
            bold_italic
            if (bold_italic and os.path.exists(bold_italic))
            else bold_file
        )
        font_alias = f"TRFont_{idx}"
        try:
            pdf.add_font(font_alias, "", regular)
            pdf.add_font(font_alias, "B", bold_file)
            pdf.add_font(font_alias, "I", italic_file)
            pdf.add_font(font_alias, "BI", bi_file)
            return font_alias, True
        except Exception:
            continue

    return "Helvetica", False


def tr_upper(text: str) -> str:
    """Türkçe kurallara uygun büyük harf dönüşümü (i -> İ, ı -> I)."""
    if not text:
        return ""
    return text.replace("i", "İ").replace("ı", "I").upper()


def tr_lower(text: str) -> str:
    """Türkçe kurallara uygun küçük harf dönüşümü (İ -> i, I -> ı)."""
    if not text:
        return ""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _break_long_words(text: str, max_len: int = 50) -> str:
    """FPDF'nin satır kıramayıp hata vermemesi için boşluksuz çok uzun kelimeleri/linkleri böler."""

    def _splitter(match):
        word = match.group(0)
        return " ".join(
            word[i : i + max_len] for i in range(0, len(word), max_len)
        )

    return re.sub(rf"\S{{{max_len + 1},}}", _splitter, text)


def clean_text(text, unicode_enabled: bool = True) -> str:
    """
    Unicode font aktifse gerçek Türkçe karakterleri (ğ, ş, ı, İ, ö, ü, ç) korur;
    yalnızca parçalanmış karakterleri normalize eder, gizli karakter/emojileri temizler
    ve çok uzun kesintisiz kelimeleri böler.
    Unicode font bulunamadıysa (Helvetica yedeği) Latin-1 karşılıklarına dönüştürür.
    """
    if text is None:
        return ""
    text = str(text)
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)

    if unicode_enabled:
        unicode_replacements = {
            "\u00a0": " ",
            "\t": "    ",
            "\u200b": "",
            "\u200c": "",
            "\u200d": "",
            "\ufeff": "",
            "\ufe0f": "",
            "→": "->",
            "←": "<-",
            "✓": "+",
            "✕": "x",
            "★": "*",
        }
        for src, dst in unicode_replacements.items():
            text = text.replace(src, dst)
        # TTF fontlarda kutucuk (□) çıkaran BMP dışı emojileri temizle
        text = "".join(ch for ch in text if ord(ch) <= 0xFFFF)
        return _break_long_words(text)

    # Yedek mod (Unicode TTF bulunamadığında)
    ascii_replacements = {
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
        "→": "->",
        "←": "<-",
        "✓": "+",
        "✕": "x",
        "★": "*",
    }
    for tr_char, en_char in ascii_replacements.items():
        text = text.replace(tr_char, en_char)

    text = text.encode("latin-1", "replace").decode("latin-1")
    return _break_long_words(text)


def _upper_for_mode(text: str, is_unicode: bool) -> str:
    cleaned = clean_text(text, is_unicode)
    return tr_upper(cleaned) if is_unicode else cleaned.upper()


def _lower_for_mode(text: str, is_unicode: bool) -> str:
    cleaned = clean_text(text, is_unicode)
    return tr_lower(cleaned) if is_unicode else cleaned.lower()


def generate_diff_cv_pdf(original_text: str, edited_text: str) -> bytes:
    """
    Orijinal CV metni ile düzenlenmiş CV metnini karşılaştırır;
    aynı kalan kısımları koyu renkte, yeni eklenen veya değişen satırları
    ise KIRMIZI renkte gösteren bir PDF üretir.
    """
    pdf = FPDF()
    font_name, is_unicode = _setup_unicode_font(pdf)
    pdf.set_left_margin(15)
    pdf.set_right_margin(15)
    pdf.set_top_margin(14)
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Üst Bilgi Notu
    pdf.set_text_color(15, 23, 42)
    pdf.set_font(font_name, "B", 13)
    pdf.set_x(15)
    pdf.cell(
        pdf.epw,
        7,
        clean_text("ATS CV Değişiklik Raporu (Track Changes)", is_unicode),
        ln=True,
    )
    pdf.set_text_color(185, 28, 28)  # Kırmızı
    pdf.set_font(font_name, "I", 9.5)
    pdf.set_x(15)
    pdf.multi_cell(
        pdf.epw,
        5,
        clean_text(
            "Not: Kırmızı renkli satırlar yapay zeka veya tarafınızca yeni eklenen / "
            "güçlendirilen kısımları gösterir.",
            is_unicode,
        ),
    )
    pdf.ln(3)

    orig_lines = [l.strip() for l in (original_text or "").splitlines() if l.strip()]
    new_lines = (edited_text or "").splitlines()

    orig_set = set(_lower_for_mode(l, is_unicode) for l in orig_lines)

    for raw_line in new_lines:
        line = raw_line.strip()
        if not line:
            pdf.ln(2.5)
            continue

        cleaned = clean_text(line, is_unicode)
        plain_check = (
            tr_lower(cleaned.lstrip("#-* ").strip())
            if is_unicode
            else cleaned.lstrip("#-* ").strip().lower()
        )
        is_changed = plain_check not in orig_set and not any(
            difflib.SequenceMatcher(None, plain_check, o).ratio() > 0.90
            for o in orig_set
        )

        if is_changed:
            pdf.set_text_color(220, 38, 38)  # Canlı Kırmızı
        else:
            pdf.set_text_color(30, 41, 59)  # Normal Koyu Renk

        if line.startswith("# "):
            pdf.set_font(font_name, "B", 16)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 8, clean_text(line[2:].strip(), is_unicode))
            pdf.ln(1)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font(font_name, "B", 11.5)
            pdf.set_x(15)
            pdf.cell(
                pdf.epw,
                6,
                _upper_for_mode(line[3:].strip(), is_unicode),
                ln=True,
            )
            y = pdf.get_y()
            pdf.set_draw_color(148, 163, 184)
            pdf.line(15, y, 195, y)
            pdf.ln(2)
        elif line.startswith("- ") or line.startswith("* "):
            pdf.set_font(font_name, "", 9.8)
            pdf.set_x(18)
            pdf.multi_cell(
                pdf.epw - 3, 5.2, clean_text(f"- {line[2:].strip()}", is_unicode)
            )
        else:
            pdf.set_font(font_name, "", 10)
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
    """Analiz sonuçlarını kapsamlı bir İK ve ATS PDF raporuna dönüştürür."""
    pdf = FPDF()
    font_name, is_unicode = _setup_unicode_font(pdf)
    pdf.set_left_margin(12)
    pdf.set_right_margin(12)
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # --- BAŞLIK ---
    pdf.set_fill_color(15, 23, 42)  # Koyu lacivert banner
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_name, "B", 18)
    pdf.set_xy(12, 9)
    pdf.cell(pdf.epw, 8, clean_text("Akıllı ATS CV Analiz Raporu", is_unicode), ln=True)
    pdf.set_font(font_name, "", 10)
    pdf.set_x(12)
    pdf.cell(
        pdf.epw,
        6,
        clean_text(
            "Kural Tabanlı + Kıdemli İK Yapay Zeka Değerlendirmesi", is_unicode
        ),
        ln=True,
    )

    # --- SKOR ÖZETİ ---
    pdf.ln(14)
    pdf.set_x(12)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font(font_name, "B", 13)
    pdf.cell(pdf.epw, 8, clean_text("1. Genel Skor Özeti", is_unicode), ln=True)
    pdf.set_font(font_name, "", 11)
    pdf.set_x(12)
    pdf.cell(
        pdf.epw,
        7,
        clean_text(
            f"Genel ATS Skoru: {final_score} / 100   |   "
            f"Kural Skoru: {rule_score} / 100   |   "
            f"Durum: {verdict}",
            is_unicode,
        ),
        ln=True,
    )
    pdf.ln(3)

    # --- KURAL TABANLI KONTROLLER ---
    pdf.set_x(12)
    pdf.set_font(font_name, "B", 13)
    pdf.cell(
        pdf.epw, 8, clean_text("2. Kural Tabanlı ATS Kontrolleri", is_unicode), ln=True
    )
    pdf.set_font(font_name, "", 10)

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
            f"GitHub: {'Var' if c.get('github') else 'Eksik'}",
            is_unicode,
        ),
    )
    pdf.set_x(12)
    pdf.multi_cell(
        pdf.epw,
        6,
        clean_text(
            f"- Kelime Sayısı: {f.get('word_count', 0)} (İdeal: 150-950)  |  "
            f"Sayfa Sayısı: {f.get('page_count', 0)} (İdeal: 1-2)",
            is_unicode,
        ),
    )
    if s.get("found"):
        pdf.set_x(12)
        pdf.multi_cell(
            pdf.epw,
            6,
            clean_text(f"- Bulunan Bölümler: {', '.join(s['found'])}", is_unicode),
        )
    if s.get("missing"):
        pdf.set_x(12)
        pdf.multi_cell(
            pdf.epw,
            6,
            clean_text(f"- Eksik Bölümler: {', '.join(s['missing'])}", is_unicode),
        )
    pdf.ln(3)

    # --- YAPAY ZEKA YORUMU (Varsa) ---
    if ai_result and ai_result.get("success"):
        data = ai_result.get("data", {})

        pdf.set_x(12)
        pdf.set_font(font_name, "B", 13)
        pdf.cell(
            pdf.epw,
            8,
            clean_text("3. Kıdemli İK Uzmanı Değerlendirmesi", is_unicode),
            ln=True,
        )

        # İlk 6 Saniye İzlenimi
        first_imp = data.get("first_impression_6sec")
        if first_imp:
            pdf.set_x(12)
            pdf.set_font(font_name, "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("İlk 6 Saniye İzlenimi:", is_unicode),
                ln=True,
            )
            pdf.set_font(font_name, "", 10)
            pdf.set_x(12)
            pdf.multi_cell(pdf.epw, 6, clean_text(first_imp, is_unicode))
            pdf.ln(2)

        # Genel Değerlendirme
        pdf.set_x(12)
        pdf.set_font(font_name, "B", 11)
        pdf.cell(
            pdf.epw, 7, clean_text("Genel Değerlendirme:", is_unicode), ln=True
        )
        pdf.set_font(font_name, "", 10)
        pdf.set_x(12)
        pdf.multi_cell(pdf.epw, 6, clean_text(data.get("summary", ""), is_unicode))
        pdf.ln(2)

        # Kategori Bazlı Puanlar
        cat_scores = data.get("category_scores", {})
        if isinstance(cat_scores, dict) and cat_scores:
            pdf.set_x(12)
            pdf.set_font(font_name, "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Kategori Bazlı İK Puanları:", is_unicode),
                ln=True,
            )
            pdf.set_font(font_name, "", 10)
            pdf.set_x(12)
            pdf.multi_cell(
                pdf.epw,
                6,
                clean_text(
                    f"- Rol / Teknik Uyum: {cat_scores.get('role_fit', 0)}/100  |  "
                    f"Ölçülebilir Etki: {cat_scores.get('impact_metrics', 0)}/100\n"
                    f"- ATS Okunabilirliği: {cat_scores.get('ats_readability', 0)}/100  |  "
                    f"Akış ve Tutarlılık: {cat_scores.get('clarity_structure', 0)}/100",
                    is_unicode,
                ),
            )
            pdf.ln(2)

        # Kırmızı Bayraklar
        red_flags = data.get("red_flags", [])
        if isinstance(red_flags, list) and red_flags:
            pdf.set_x(12)
            pdf.set_font(font_name, "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Kırmızı Bayraklar ve Riskler:", is_unicode),
                ln=True,
            )
            pdf.set_font(font_name, "", 10)
            for flag in red_flags:
                pdf.set_x(12)
                pdf.multi_cell(pdf.epw, 6, clean_text(f"- {flag}", is_unicode))
            pdf.ln(2)

        # Eksik Yetkinlikler
        missing_skills = data.get("missing_skills", [])
        if isinstance(missing_skills, list) and missing_skills:
            pdf.set_x(12)
            pdf.set_font(font_name, "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Eksik Kritik Yetkinlikler:", is_unicode),
                ln=True,
            )
            pdf.set_font(font_name, "", 10)
            for skill in missing_skills:
                pdf.set_x(12)
                pdf.multi_cell(pdf.epw, 6, clean_text(f"- {skill}", is_unicode))
            pdf.ln(2)

        # Anahtar Kelime Köprüsü
        kw_bridge = data.get("keyword_bridge", [])
        if isinstance(kw_bridge, list) and kw_bridge:
            pdf.set_x(12)
            pdf.set_font(font_name, "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Eksik Anahtar Kelime Köprüsü:", is_unicode),
                ln=True,
            )
            pdf.set_font(font_name, "", 10)
            for item in kw_bridge:
                if not isinstance(item, dict):
                    continue
                pdf.set_x(12)
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    clean_text(
                        f"- {item.get('keyword', '')} ({item.get('where_to_add', '')}): "
                        f"{item.get('example_sentence', '')}",
                        is_unicode,
                    ),
                )
            pdf.ln(2)

        # Cümle Güçlendirme Önerileri
        improvements = data.get("bullet_improvements", [])
        if isinstance(improvements, list) and improvements:
            pdf.set_x(12)
            pdf.set_font(font_name, "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Güçlendirilebilecek Cümleler:", is_unicode),
                ln=True,
            )
            pdf.set_font(font_name, "", 10)
            for item in improvements:
                if not isinstance(item, dict):
                    continue
                pdf.set_x(12)
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    clean_text(f"Mevcut: {item.get('original', '')}", is_unicode),
                )
                pdf.set_x(12)
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    clean_text(f"Önerilen: {item.get('improved', '')}", is_unicode),
                )
                pdf.ln(2)

        # Mülakat Soruları Simülasyonu
        questions = data.get("interview_questions", [])
        if isinstance(questions, list) and questions:
            pdf.set_x(12)
            pdf.set_font(font_name, "B", 11)
            pdf.cell(
                pdf.epw,
                7,
                clean_text("Mülakatta Sorulması Muhtemel Sorular:", is_unicode),
                ln=True,
            )
            pdf.set_font(font_name, "", 10)
            for idx, q in enumerate(questions, 1):
                if not isinstance(q, dict):
                    continue
                pdf.set_x(12)
                pdf.multi_cell(
                    pdf.epw,
                    6,
                    clean_text(
                        f"{idx}. Soru: {q.get('question', '')}\n"
                        f"   Neden soruluyor: {q.get('why_asked', '')}",
                        is_unicode,
                    ),
                )
                pdf.ln(1)
            pdf.ln(1)

        # Acil Aksiyon Planı
        action_plan = data.get("action_plan", [])
        if isinstance(action_plan, list) and action_plan:
            pdf.set_x(12)
            pdf.set_font(font_name, "B", 11)
            pdf.cell(
                pdf.epw, 7, clean_text("Acil Aksiyon Planı:", is_unicode), ln=True
            )
            pdf.set_font(font_name, "", 10)
            for i, step in enumerate(action_plan, 1):
                pdf.set_x(12)
                pdf.multi_cell(pdf.epw, 6, clean_text(f"{i}. {step}", is_unicode))

    return bytes(pdf.output())


def generate_clean_cv_pdf(cv_markdown_text: str) -> bytes:
    """
    Canlı editörden gelen ATS uyumlu CV metnini sade, tek sütunlu
    ve profesyonel bir başvuru CV'si (PDF) olarak üretir.
    """
    pdf = FPDF()
    font_name, is_unicode = _setup_unicode_font(pdf)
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
            pdf.set_font(font_name, "B", 18)
            pdf.set_x(15)
            pdf.multi_cell(
                pdf.epw, 8, clean_text(title, is_unicode), align="C"
            )
            pdf.ln(1)

        elif line.startswith("## "):
            heading = _upper_for_mode(line[3:].strip(), is_unicode)
            pdf.ln(2)
            pdf.set_text_color(30, 58, 138)
            pdf.set_font(font_name, "B", 11.5)
            pdf.set_x(15)
            pdf.cell(pdf.epw, 6, heading, ln=True)
            y = pdf.get_y()
            pdf.set_draw_color(148, 163, 184)
            pdf.line(15, y, 195, y)
            pdf.ln(2)

        elif line.startswith("### "):
            sub = line[4:].strip()
            pdf.set_text_color(15, 23, 42)
            pdf.set_font(font_name, "B", 10.5)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 5.5, clean_text(sub, is_unicode))

        elif line.startswith("- ") or line.startswith("* "):
            bullet_text = line[2:].strip()
            pdf.set_text_color(30, 41, 59)
            pdf.set_font(font_name, "", 9.8)
            pdf.set_x(18)
            pdf.multi_cell(
                pdf.epw - 3, 5.2, clean_text(f"- {bullet_text}", is_unicode)
            )

        else:
            pdf.set_text_color(30, 41, 59)
            pdf.set_font(font_name, "", 10)
            pdf.set_x(15)
            pdf.multi_cell(pdf.epw, 5.5, clean_text(line, is_unicode))

    return bytes(pdf.output())


def generate_templated_cv_pdf(
    template: dict,
    style: str = "Modern Klasik",
    photo_bytes: bytes = None,
    accent_color: str = "Lacivert",
) -> bytes:
    """
    Yapısal CV verisini (template dict) seçilen şablona
    ('Modern Klasik', 'Minimalist Teknik', 'Yönetici') ve
    seçilen ana renge ('Lacivert', 'Petrol Yeşili', 'Bordo', 'Antrasit') göre
    gerçek Türkçe karakter destekli profesyonel bir A4 PDF CV olarak üretir.
    Fotoğraf yüklendiyse otomatik 3:4 oranında kırpıp sol üst köşeye çerçeveyle
    yerleştirir ve tüm başlık/iletişim yazılarını fotoğrafın sağına kaydırır.
    """
    pdf = FPDF()
    font_name, is_unicode = _setup_unicode_font(pdf)
    margin = 14
    pdf.set_left_margin(margin)
    pdf.set_right_margin(margin)
    pdf.set_top_margin(12)
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()

    # Kullanıcının seçebileceği kurumsal vurgu renkleri (R, G, B)
    color_palettes = {
        "Lacivert": (30, 58, 138),
        "Petrol Yeşili": (15, 118, 110),
        "Bordo": (136, 19, 55),
        "Antrasit": (51, 65, 85),
    }
    accent = color_palettes.get(accent_color, (30, 58, 138))
    primary = (15, 23, 42)   # Başlıklar için koyu ana renk
    muted = (71, 85, 105)    # Tarih ve alt metinler için gri ton

    # Şablon yapısını belirle
    if style == "Minimalist Teknik":
        use_banner = False
        use_sidebar_stripe = False
    elif style == "Yönetici":
        use_banner = False
        use_sidebar_stripe = True
    else:  # Modern Klasik
        use_banner = True
        use_sidebar_stripe = False

    # İsteğe bağlı sol vurgu şeridi (Yönetici şablonu)
    if use_sidebar_stripe:
        pdf.set_fill_color(*accent)
        pdf.rect(0, 0, 5, 297, "F")

    # --- ÜST BAŞLIK (AD, UNVAN, İLETİŞİM) ---
    full_name = _upper_for_mode(template.get("full_name", ""), is_unicode) or "AD SOYAD"
    title = clean_text(template.get("title", ""), is_unicode)

    contact_items = []
    for key in ("email", "phone", "location", "linkedin", "github"):
        val = str(template.get(key) or "").strip()
        if val:
            contact_items.append(clean_text(val, is_unicode))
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
        pdf.set_font(font_name, "B", 19)
        pdf.cell(
            header_w,
            8,
            full_name,
            ln=True,
            align="L" if photo_bytes else "C",
        )
        if title:
            pdf.set_font(font_name, "", 11)
            pdf.set_x(text_x)
            pdf.cell(
                header_w,
                6,
                title,
                ln=True,
                align="L" if photo_bytes else "C",
            )
        if contact_line:
            pdf.set_font(font_name, "", 8.8)
            pdf.set_x(text_x)
            pdf.multi_cell(
                header_w,
                5,
                contact_line,
                align="L" if photo_bytes else "C",
            )
        pdf.set_y(43)
    else:
        pdf.set_text_color(*primary)
        pdf.set_font(font_name, "B", 20)
        pdf.set_xy(text_x, 12)
        pdf.cell(header_w, 9, full_name, ln=True, align="L")
        if title:
            pdf.set_text_color(*accent)
            pdf.set_font(font_name, "B", 11)
            pdf.set_x(text_x)
            pdf.cell(header_w, 6, title, ln=True, align="L")
        if contact_line:
            pdf.set_text_color(*muted)
            pdf.set_font(font_name, "", 9)
            pdf.set_x(text_x)
            pdf.multi_cell(header_w, 5, contact_line)
        pdf.ln(2)
        if photo_bytes and pdf.get_y() < 41:
            pdf.set_y(41)
        y = pdf.get_y()
        pdf.set_draw_color(*accent)
        pdf.set_line_width(0.6)
        pdf.line(margin, y, 210 - margin, y)
        pdf.set_line_width(0.2)
        pdf.ln(4)

    # --- STANDART 3:4 VESİKALIK FOTOĞRAF (Sol Üst Köşe, Otomatik Kırpılmış) ---
    if photo_bytes:
        processed_photo = prepare_cv_photo_bytes(photo_bytes)
        suffix = _detect_image_suffix(processed_photo)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(processed_photo)
            tmp_path = tmp.name
        try:
            photo_y = 5 if use_banner else 10
            pdf.set_fill_color(255, 255, 255)
            if use_banner:
                pdf.set_draw_color(255, 255, 255)
            else:
                pdf.set_draw_color(203, 213, 225)
            pdf.set_line_width(0.35)
            pdf.rect(
                photo_x - 0.7,
                photo_y - 0.7,
                photo_w + 1.4,
                photo_h + 1.4,
                "FD",
            )
            pdf.set_line_width(0.2)
            pdf.image(tmp_path, x=photo_x, y=photo_y, w=photo_w, h=photo_h)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _section_header(sec_title: str):
        pdf.ln(2)
        pdf.set_x(margin)
        pdf.set_text_color(*accent)
        pdf.set_font(font_name, "B", 11)
        pdf.cell(pdf.epw, 6, _upper_for_mode(sec_title, is_unicode), ln=True)
        y_pos = pdf.get_y()
        pdf.set_draw_color(203, 213, 225)
        pdf.line(margin, y_pos, 210 - margin, y_pos)
        pdf.ln(2)

    # --- ÖZET ---
    summary = str(template.get("summary") or "").strip()
    if summary:
        _section_header("Özet")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font(font_name, "", 9.8)
        pdf.set_x(margin)
        pdf.multi_cell(pdf.epw, 5.2, clean_text(summary, is_unicode))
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
            role = clean_text(exp.get("role", ""), is_unicode)
            company = clean_text(exp.get("company", ""), is_unicode)
            dates = clean_text(exp.get("dates", ""), is_unicode)
            header_left = (
                f"{role} - {company}" if (role and company) else (role or company)
            )

            pdf.set_x(margin)
            pdf.set_text_color(*primary)
            pdf.set_font(font_name, "B", 10.2)
            if dates:
                pdf.cell(pdf.epw * 0.72, 5.5, header_left)
                pdf.set_text_color(*muted)
                pdf.set_font(font_name, "I", 9.2)
                pdf.cell(pdf.epw * 0.28, 5.5, dates, ln=True, align="R")
            else:
                pdf.cell(pdf.epw, 5.5, header_left, ln=True)

            bullets = str(exp.get("bullets") or "").splitlines()
            pdf.set_text_color(30, 41, 59)
            pdf.set_font(font_name, "", 9.5)
            for b in bullets:
                b_clean = b.strip().lstrip("-*• ").strip()
                if b_clean:
                    pdf.set_x(margin + 3)
                    pdf.multi_cell(
                        pdf.epw - 3, 5, clean_text(f"- {b_clean}", is_unicode)
                    )
            pdf.ln(2)

    # --- EĞİTİM ---
    educations = template.get("education") or []
    valid_edu = [
        ed
        for ed in educations
        if isinstance(ed, dict) and (ed.get("school") or ed.get("degree"))
    ]
    if valid_edu:
        _section_header("Eğitim")
        for ed in valid_edu:
            degree = clean_text(ed.get("degree", ""), is_unicode)
            school = clean_text(ed.get("school", ""), is_unicode)
            dates = clean_text(ed.get("dates", ""), is_unicode)
            details = clean_text(ed.get("details", ""), is_unicode)

            pdf.set_x(margin)
            pdf.set_text_color(*primary)
            pdf.set_font(font_name, "B", 10)
            left_text = f"{school}" if school else degree
            if dates:
                pdf.cell(pdf.epw * 0.72, 5.2, left_text)
                pdf.set_text_color(*muted)
                pdf.set_font(font_name, "I", 9.2)
                pdf.cell(pdf.epw * 0.28, 5.2, dates, ln=True, align="R")
            else:
                pdf.cell(pdf.epw, 5.2, left_text, ln=True)

            if degree and school:
                pdf.set_x(margin)
                pdf.set_text_color(30, 41, 59)
                pdf.set_font(font_name, "", 9.5)
                pdf.multi_cell(pdf.epw, 5, degree)
            if details:
                pdf.set_x(margin)
                pdf.set_text_color(*muted)
                pdf.set_font(font_name, "I", 9.2)
                pdf.multi_cell(pdf.epw, 4.8, details)
            pdf.ln(1.5)

    # --- PROJELER ---
    projects = template.get("projects") or []
    valid_proj = [p for p in projects if isinstance(p, dict) and p.get("name")]
    if valid_proj:
        _section_header("Projeler")
        for proj in valid_proj:
            name = clean_text(proj.get("name", ""), is_unicode)
            tech = clean_text(proj.get("tech", ""), is_unicode)
            desc = clean_text(proj.get("description", ""), is_unicode)

            pdf.set_x(margin)
            pdf.set_text_color(*primary)
            pdf.set_font(font_name, "B", 10)
            proj_title = f"{name}  ({tech})" if tech else name
            pdf.multi_cell(pdf.epw, 5.2, proj_title)
            if desc:
                pdf.set_x(margin + 3)
                pdf.set_text_color(30, 41, 59)
                pdf.set_font(font_name, "", 9.5)
                pdf.multi_cell(
                    pdf.epw - 3, 5, clean_text(f"- {desc}", is_unicode)
                )
            pdf.ln(1.5)

    # --- YETKİNLİKLER ---
    skills = str(template.get("skills") or "").strip()
    if skills:
        _section_header("Yetkinlikler")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font(font_name, "", 9.6)
        pdf.set_x(margin)
        pdf.multi_cell(pdf.epw, 5.2, clean_text(skills, is_unicode))
        pdf.ln(1)

    # --- SERTİFİKALAR ---
    certs = str(template.get("certificates") or "").strip()
    if certs:
        _section_header("Sertifikalar ve Eğitimler")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font(font_name, "", 9.5)
        for c_line in certs.splitlines():
            c_clean = c_line.strip().lstrip("-*• ").strip()
            if c_clean:
                pdf.set_x(margin + 3)
                pdf.multi_cell(
                    pdf.epw - 3, 5, clean_text(f"- {c_clean}", is_unicode)
                )

    return bytes(pdf.output())
