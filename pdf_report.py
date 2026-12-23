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


def _estimate_lines(pdf: FPDF, text: str, max_w: float) -> int:
    """Metnin verilen genişlikte kaç satır kaplayacağını fpdf2 sürümünden bağımsız tahmin eder."""
    if not text:
        return 0
    if max_w <= 1:
        return 1
    try:
        lines = pdf.multi_cell(max_w, 5, text, dry_run=True, output="LINES")
        return max(1, len(lines))
    except TypeError:
        try:
            lines = pdf.multi_cell(max_w, 5, text, split_only=True)
            return max(1, len(lines))
        except Exception:
            words = text.split()
            line_count = 1
            cur_w = 0.0
            space_w = pdf.get_string_width(" ")
            for w in words:
                ww = pdf.get_string_width(w)
                if cur_w > 0 and cur_w + space_w + ww > max_w:
                    line_count += 1
                    cur_w = ww
                else:
                    cur_w = ww if cur_w == 0 else cur_w + space_w + ww
            return line_count


def _draw_pill_box(
    pdf: FPDF, x: float, y: float, w: float, h: float, radius: float = 1.6
):
    """Yuvarlatılmış etiket kutusu çizer; eski fpdf2 sürümünde düz köşeye döner."""
    try:
        pdf.rect(
            x, y, w, h, style="FD", round_corners=True, corner_radius=radius
        )
    except TypeError:
        pdf.rect(x, y, w, h, style="FD")


def _draw_bullet_item(
    pdf: FPDF,
    font_name: str,
    is_unicode: bool,
    text: str,
    start_x: float,
    total_w: float,
    line_h: float = 4.9,
    font_size: float = 9.4,
):
    """Gerçek madde imi (•) ve asılı girinti (hanging indent) ile madde çizer."""
    cleaned = clean_text(text, is_unicode)
    if not cleaned:
        return
    bullet = "•" if is_unicode else "-"
    indent_w = 4.0

    pdf.set_font(font_name, "", font_size)
    pdf.set_text_color(30, 41, 59)
    if pdf.get_y() + line_h > pdf.page_break_trigger:
        pdf.add_page()

    y_before = pdf.get_y()
    pdf.set_xy(start_x, y_before)
    pdf.cell(indent_w, line_h, bullet)
    pdf.set_xy(start_x + indent_w, y_before)
    pdf.multi_cell(total_w - indent_w, line_h, cleaned, align="L")


def _draw_title_with_date(
    pdf: FPDF,
    font_name: str,
    is_unicode: bool,
    left_text: str,
    dates: str,
    margin: float,
    total_w: float,
    primary_color: tuple,
    muted_color: tuple,
    title_size: float = 10.2,
    date_size: float = 9.0,
    line_h: float = 5.3,
):
    """
    Başlık ve tarih bilgisini dinamik genişlikle yerleştirir.
    Uzun pozisyon/okul adları tarihle çarpışmadan alt satıra sarar.
    """
    start_y = pdf.get_y()
    left_clean = clean_text(left_text, is_unicode)
    dates_clean = clean_text(dates, is_unicode) if dates else ""

    if dates_clean:
        pdf.set_font(font_name, "I", date_size)
        date_w = min(pdf.get_string_width(dates_clean) + 2.0, total_w * 0.36)
        gap = 5.0
        left_w = total_w - date_w - gap

        # Sağdaki tarih (ilk satır üst hizasında, sağa yaslı)
        pdf.set_xy(margin + total_w - date_w, start_y)
        pdf.set_text_color(*muted_color)
        pdf.multi_cell(date_w, line_h, dates_clean, align="R")
        end_date_y = pdf.get_y()

        # Soldaki başlık (gerekirse alt satıra iner, tarihe değmez)
        pdf.set_xy(margin, start_y)
        pdf.set_text_color(*primary_color)
        pdf.set_font(font_name, "B", title_size)
        pdf.multi_cell(left_w, line_h, left_clean, align="L")
        end_left_y = pdf.get_y()

        pdf.set_y(max(end_left_y, end_date_y))
    else:
        pdf.set_xy(margin, start_y)
        pdf.set_text_color(*primary_color)
        pdf.set_font(font_name, "B", title_size)
        pdf.multi_cell(total_w, line_h, left_clean, align="L")


def _draw_skill_pills(
    pdf: FPDF,
    font_name: str,
    is_unicode: bool,
    skills_text: str,
    margin: float,
    max_w: float,
    accent: tuple,
    minimal_mode: bool = False,
):
    """Yetkinlikleri yumuşak renkli, ATS uyumlu gerçek metin etiketleri (pill) halinde çizer."""
    tokens = []
    for part in re.split(r"[,;\n|•]+", skills_text):
        tok = part.strip().lstrip("-*• ").strip()
        if tok:
            tokens.append(clean_text(tok, is_unicode))
    if not tokens:
        return

    if minimal_mode:
        pill_bg = (241, 245, 249)
        pill_border = (203, 213, 225)
        pill_text = (30, 41, 59)
    else:
        pill_bg = tuple(int(c * 0.09 + 255 * 0.91) for c in accent)
        pill_border = tuple(int(c * 0.28 + 255 * 0.72) for c in accent)
        pill_text = accent

    pdf.set_font(font_name, "B", 8.5)
    pad_x = 3.2
    pill_h = 6.0
    gap_x = 2.2
    gap_y = 2.2

    cur_x = margin
    cur_y = pdf.get_y()
    row_has_pill = False
    pdf.set_line_width(0.25)

    for tok in tokens:
        pill_w = pdf.get_string_width(tok) + (pad_x * 2)

        if pill_w > max_w:
            if row_has_pill:
                cur_y += pill_h + gap_y
                cur_x = margin
                row_has_pill = False
            line_count = _estimate_lines(pdf, tok, max_w - (pad_x * 2))
            box_h = max(pill_h, line_count * 4.8 + 1.5)
            if cur_y + box_h > pdf.page_break_trigger:
                pdf.add_page()
                cur_y = pdf.get_y()
            pdf.set_fill_color(*pill_bg)
            pdf.set_draw_color(*pill_border)
            pdf.set_text_color(*pill_text)
            pdf.set_xy(margin, cur_y)
            pdf.multi_cell(max_w, 4.8, tok, border=1, fill=True, align="L")
            cur_y = pdf.get_y() + gap_y
            cur_x = margin
            continue

        if row_has_pill and (cur_x + pill_w) > (margin + max_w):
            cur_x = margin
            cur_y += pill_h + gap_y
            row_has_pill = False

        if cur_y + pill_h > pdf.page_break_trigger:
            pdf.add_page()
            cur_y = pdf.get_y()
            cur_x = margin
            row_has_pill = False

        pdf.set_fill_color(*pill_bg)
        pdf.set_draw_color(*pill_border)
        pdf.set_text_color(*pill_text)
        _draw_pill_box(pdf, cur_x, cur_y, pill_w, pill_h, radius=1.6)
        pdf.set_xy(cur_x, cur_y)
        pdf.cell(pill_w, pill_h, tok, align="C")
        cur_x += pill_w + gap_x
        row_has_pill = True

    pdf.set_y((cur_y + pill_h + 2.0) if row_has_pill else (cur_y + 1.0))
    pdf.set_line_width(0.2)
    pdf.set_draw_color(203, 213, 225)


class _TemplatedCVPDF(FPDF):
    """2+ sayfalık CV'lerde sağ altta 'Sayfa X / Y' numarası gösteren özel FPDF sınıfı."""

    def __init__(
        self,
        show_page_numbers: bool = False,
        total_pages: int = 1,
        footer_font: str = "Helvetica",
        footer_margin: float = 14,
    ):
        super().__init__()
        self._show_page_numbers = show_page_numbers
        self._total_pages = total_pages
        self._footer_font = footer_font
        self._footer_margin = footer_margin

    def footer(self):
        if not self._show_page_numbers or self._total_pages <= 1:
            return
        with self.local_context():
            self.set_y(-10)
            self.set_x(self._footer_margin)
            self.set_font(self._footer_font, "", 8.0)
            self.set_text_color(100, 116, 139)
            self.cell(
                self.epw,
                5,
                f"Sayfa {self.page_no()} / {self._total_pages}",
                align="R",
            )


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


def _render_templated_cv_pdf(
    template: dict,
    style: str,
    processed_photo: bytes,
    accent_color: str,
    show_page_numbers: bool,
    total_pages: int,
) -> _TemplatedCVPDF:
    """Seçilen şablona ve renge göre tek geçişli A4 CV PDF nesnesi oluşturur."""
    margin = 14
    pdf = _TemplatedCVPDF(
        show_page_numbers=show_page_numbers,
        total_pages=total_pages,
        footer_margin=margin,
    )
    font_name, is_unicode = _setup_unicode_font(pdf)
    pdf._footer_font = font_name

    pdf.set_left_margin(margin)
    pdf.set_right_margin(margin)
    pdf.set_top_margin(12)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Kullanıcının seçebileceği kurumsal vurgu renkleri (R, G, B)
    color_palettes = {
        "Lacivert": (30, 58, 138),
        "Petrol Yeşili": (15, 118, 110),
        "Bordo": (136, 19, 55),
        "Antrasit": (51, 65, 85),
    }
    accent = color_palettes.get(accent_color, (30, 58, 138))
    primary = (15, 23, 42)
    muted = (71, 85, 105)

    # 1. Adım kartları, 6. Adım canlı önizleme ve PDF için birebir uyumlu 3 şablon:
    # - Modern Klasik: Beyaz sade üst başlık, altında vurgu renkli çizgi, renkli etiket yetkinlikler
    # - Minimalist Teknik: Sade/ortalı üst başlık, ince çizgiler, bol nefes alanı, nötr etiketler
    # - Yönetici: Üstte renkli kalın şerit (banner), sol vurgu çubuklu koyu bölüm başlıkları
    is_executive = style == "Yönetici"
    is_minimal = style == "Minimalist Teknik"
    use_banner = is_executive

    full_name = _upper_for_mode(template.get("full_name", ""), is_unicode) or "AD SOYAD"
    title = clean_text(template.get("title", ""), is_unicode)

    contact_items = []
    for key in ("email", "phone", "location", "linkedin", "github"):
        val = str(template.get(key) or "").strip()
        if val:
            contact_items.append(clean_text(val, is_unicode))
    contact_line = "  |  ".join(contact_items)

    photo_w = 21
    photo_h = 28
    photo_x = margin
    if processed_photo:
        text_x = margin + photo_w + 6
        header_w = (210 - margin) - text_x
    else:
        text_x = margin
        header_w = pdf.epw

    # Metin satır sayılarını önceden hesaplayarak banner/başlık taşmasını önle
    name_size = 19 if use_banner else 20
    title_size = 10.8 if use_banner else 11.0
    contact_size = 8.7

    pdf.set_font(font_name, "B", name_size)
    name_lines = _estimate_lines(pdf, full_name, header_w)

    title_lines = 0
    if title:
        pdf.set_font(font_name, "" if use_banner else "B", title_size)
        title_lines = _estimate_lines(pdf, title, header_w)

    contact_lines = 0
    if contact_line:
        pdf.set_font(font_name, "", contact_size)
        contact_lines = _estimate_lines(pdf, contact_line, header_w)

    name_block_h = name_lines * 8.2
    title_block_h = (title_lines * 5.8 + 0.5) if title else 0
    contact_block_h = (contact_lines * 4.7 + 1.0) if contact_line else 0
    text_block_h = name_block_h + title_block_h + contact_block_h

    if use_banner:
        content_h = max(text_block_h, photo_h if processed_photo else 0)
        banner_h = max(36, content_h + 14)
        photo_y = (banner_h - photo_h) / 2
        text_start_y = (banner_h - text_block_h) / 2
        align_mode = "L" if processed_photo else "C"

        pdf.set_fill_color(*accent)
        pdf.rect(0, 0, 210, banner_h, "F")
        pdf.set_text_color(255, 255, 255)
        pdf.set_xy(text_x, text_start_y)
        pdf.set_font(font_name, "B", name_size)
        pdf.multi_cell(header_w, 8.2, full_name, align=align_mode)
        if title:
            pdf.set_y(pdf.get_y() + 0.5)
            pdf.set_x(text_x)
            pdf.set_font(font_name, "", title_size)
            pdf.multi_cell(header_w, 5.8, title, align=align_mode)
        if contact_line:
            pdf.set_y(pdf.get_y() + 1.0)
            pdf.set_x(text_x)
            pdf.set_font(font_name, "", contact_size)
            pdf.multi_cell(header_w, 4.7, contact_line, align=align_mode)
        pdf.set_y(banner_h + 5)
    else:
        top_y = 13 if is_minimal else 12
        content_h = max(text_block_h, photo_h if processed_photo else 0)
        photo_y = top_y + (content_h - photo_h) / 2
        text_start_y = top_y + (content_h - text_block_h) / 2
        align_mode = "C" if (is_minimal and not processed_photo) else "L"

        pdf.set_xy(text_x, text_start_y)
        pdf.set_text_color(*primary)
        pdf.set_font(font_name, "B", name_size)
        pdf.multi_cell(header_w, 8.2, full_name, align=align_mode)
        if title:
            pdf.set_y(pdf.get_y() + 0.5)
            pdf.set_x(text_x)
            pdf.set_text_color(*muted if is_minimal else accent)
            pdf.set_font(font_name, "" if is_minimal else "B", title_size)
            pdf.multi_cell(header_w, 5.8, title, align=align_mode)
        if contact_line:
            pdf.set_y(pdf.get_y() + 1.0)
            pdf.set_x(text_x)
            pdf.set_text_color(*muted)
            pdf.set_font(font_name, "", contact_size)
            pdf.multi_cell(header_w, 4.7, contact_line, align=align_mode)

        line_y = top_y + content_h + 4
        pdf.set_draw_color(*accent)
        pdf.set_line_width(0.45 if is_minimal else 0.7)
        pdf.line(margin, line_y, 210 - margin, line_y)
        pdf.set_line_width(0.2)
        pdf.set_y(line_y + (5 if is_minimal else 4))

    # --- STANDART 3:4 VESİKALIK FOTOĞRAF (Sol Üst Köşe, Otomatik Kırpılmış) ---
    if processed_photo:
        suffix = _detect_image_suffix(processed_photo)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(processed_photo)
            tmp_path = tmp.name
        try:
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

    def _ensure_space(needed_mm: float):
        if pdf.get_y() > 24 and (pdf.get_y() + needed_mm) > pdf.page_break_trigger:
            pdf.add_page()

    def _section_header(sec_title: str, min_content_h: float = 16.0):
        top_pad = 3.5 if is_minimal else 2.5
        # Yetim başlık koruması: başlık + en az ilk içerik satırı sığmıyorsa yeni sayfaya geç
        _ensure_space(top_pad + 8.5 + min_content_h)

        pdf.ln(top_pad)
        y_head = pdf.get_y()
        heading_txt = _upper_for_mode(sec_title, is_unicode)

        if is_executive:
            pdf.set_fill_color(*accent)
            pdf.rect(margin, y_head + 0.8, 1.4, 4.4, "F")
            pdf.set_xy(margin + 3.4, y_head)
            pdf.set_text_color(*primary)
            pdf.set_font(font_name, "B", 10.8)
            pdf.cell(pdf.epw - 3.4, 6, heading_txt, ln=True)
            y_pos = pdf.get_y() + 0.4
            pdf.set_draw_color(203, 213, 225)
            pdf.set_line_width(0.25)
            pdf.line(margin, y_pos, 210 - margin, y_pos)
            pdf.set_line_width(0.2)
            pdf.set_y(y_pos + 2.5)
        elif is_minimal:
            pdf.set_xy(margin, y_head)
            pdf.set_text_color(*accent)
            pdf.set_font(font_name, "B", 10.0)
            pdf.cell(pdf.epw, 5.8, heading_txt, ln=True)
            y_pos = pdf.get_y() + 0.2
            pdf.set_draw_color(148, 163, 184)
            pdf.set_line_width(0.2)
            pdf.line(margin, y_pos, 210 - margin, y_pos)
            pdf.set_y(y_pos + 2.8)
        else:
            pdf.set_xy(margin, y_head)
            pdf.set_text_color(*accent)
            pdf.set_font(font_name, "B", 10.8)
            pdf.cell(pdf.epw, 6, heading_txt, ln=True)
            y_pos = pdf.get_y() + 0.3
            pdf.set_draw_color(203, 213, 225)
            pdf.set_line_width(0.25)
            pdf.line(margin, y_pos, 210 - margin, y_pos)
            pdf.set_line_width(0.2)
            pdf.set_y(y_pos + 2.5)

    # --- ÖZET ---
    summary = str(template.get("summary") or "").strip()
    if summary:
        _section_header("Özet", min_content_h=14.0)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font(font_name, "", 9.6)
        pdf.set_x(margin)
        pdf.multi_cell(pdf.epw, 5.1, clean_text(summary, is_unicode))
        pdf.ln(1.5)

    # --- DENEYİM ---
    experiences = template.get("experience") or []
    valid_exp = [
        e
        for e in experiences
        if isinstance(e, dict) and (e.get("role") or e.get("company"))
    ]
    if valid_exp:
        _section_header("Deneyim", min_content_h=20.0)
        for exp in valid_exp:
            role = str(exp.get("role") or "").strip()
            company = str(exp.get("company") or "").strip()
            dates = str(exp.get("dates") or "").strip()
            header_left = (
                f"{role} - {company}" if (role and company) else (role or company)
            )
            _ensure_space(16.0)
            _draw_title_with_date(
                pdf=pdf,
                font_name=font_name,
                is_unicode=is_unicode,
                left_text=header_left,
                dates=dates,
                margin=margin,
                total_w=pdf.epw,
                primary_color=primary,
                muted_color=muted,
                title_size=10.1,
                date_size=9.0,
                line_h=5.3,
            )
            pdf.ln(0.6)
            for b in str(exp.get("bullets") or "").splitlines():
                b_clean = b.strip().lstrip("-*• ").strip()
                if b_clean:
                    _draw_bullet_item(
                        pdf=pdf,
                        font_name=font_name,
                        is_unicode=is_unicode,
                        text=b_clean,
                        start_x=margin + 2.0,
                        total_w=pdf.epw - 2.0,
                        line_h=4.9,
                        font_size=9.4,
                    )
            pdf.ln(2.5 if is_minimal else 2.0)

    # --- EĞİTİM ---
    educations = template.get("education") or []
    valid_edu = [
        ed
        for ed in educations
        if isinstance(ed, dict) and (ed.get("school") or ed.get("degree"))
    ]
    if valid_edu:
        _section_header("Eğitim", min_content_h=16.0)
        for ed in valid_edu:
            degree = str(ed.get("degree") or "").strip()
            school = str(ed.get("school") or "").strip()
            dates = str(ed.get("dates") or "").strip()
            details = str(ed.get("details") or "").strip()
            left_text = school if school else degree

            _ensure_space(15.0)
            _draw_title_with_date(
                pdf=pdf,
                font_name=font_name,
                is_unicode=is_unicode,
                left_text=left_text,
                dates=dates,
                margin=margin,
                total_w=pdf.epw,
                primary_color=primary,
                muted_color=muted,
                title_size=10.0,
                date_size=9.0,
                line_h=5.2,
            )
            if degree and school:
                pdf.set_x(margin)
                pdf.set_text_color(30, 41, 59)
                pdf.set_font(font_name, "", 9.4)
                pdf.multi_cell(pdf.epw, 4.9, clean_text(degree, is_unicode))
            if details:
                pdf.set_x(margin)
                pdf.set_text_color(*muted)
                pdf.set_font(font_name, "I", 9.0)
                pdf.multi_cell(pdf.epw, 4.7, clean_text(details, is_unicode))
            pdf.ln(2.2 if is_minimal else 1.8)

    # --- PROJELER ---
    projects = template.get("projects") or []
    valid_proj = [p for p in projects if isinstance(p, dict) and p.get("name")]
    if valid_proj:
        _section_header("Projeler", min_content_h=16.0)
        for proj in valid_proj:
            name = clean_text(proj.get("name", ""), is_unicode)
            tech = clean_text(proj.get("tech", ""), is_unicode)
            desc = str(proj.get("description") or "").strip()

            _ensure_space(14.0)
            pdf.set_x(margin)
            pdf.set_text_color(*primary)
            pdf.set_font(font_name, "B", 9.9)
            proj_title = f"{name}  ({tech})" if tech else name
            pdf.multi_cell(pdf.epw, 5.2, proj_title)
            if desc:
                pdf.ln(0.4)
                _draw_bullet_item(
                    pdf=pdf,
                    font_name=font_name,
                    is_unicode=is_unicode,
                    text=desc,
                    start_x=margin + 2.0,
                    total_w=pdf.epw - 2.0,
                    line_h=4.9,
                    font_size=9.4,
                )
            pdf.ln(2.2 if is_minimal else 1.8)

    # --- YETKİNLİKLER (Kutucuk / Etiket) ---
    skills = str(template.get("skills") or "").strip()
    if skills:
        _section_header("Yetkinlikler", min_content_h=14.0)
        _draw_skill_pills(
            pdf=pdf,
            font_name=font_name,
            is_unicode=is_unicode,
            skills_text=skills,
            margin=margin,
            max_w=pdf.epw,
            accent=accent,
            minimal_mode=is_minimal,
        )

    # --- SERTİFİKALAR ---
    certs = str(template.get("certificates") or "").strip()
    if certs:
        _section_header("Sertifikalar ve Eğitimler", min_content_h=12.0)
        for c_line in certs.splitlines():
            c_clean = c_line.strip().lstrip("-*• ").strip()
            if c_clean:
                _draw_bullet_item(
                    pdf=pdf,
                    font_name=font_name,
                    is_unicode=is_unicode,
                    text=c_clean,
                    start_x=margin + 2.0,
                    total_w=pdf.epw - 2.0,
                    line_h=4.9,
                    font_size=9.4,
                )

    return pdf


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
    profesyonel bir A4 PDF CV olarak üretir.
    - Asılı girintili gerçek madde imleri (•)
    - Etiket/kutucuk görünümünde ATS uyumlu yetkinlikler
    - Çakışmayan dinamik tarih hizalaması
    - Yetim başlık koruması ve 2+ sayfada sağ alt 'Sayfa X / Y' numarası
    """
    processed_photo = (
        prepare_cv_photo_bytes(photo_bytes) if photo_bytes else None
    )

    # 1. geçiş: toplam sayfa sayısını öğren (1 sayfaysa sayfa numarası hiç basılmaz)
    first_pass = _render_templated_cv_pdf(
        template=template,
        style=style,
        processed_photo=processed_photo,
        accent_color=accent_color,
        show_page_numbers=False,
        total_pages=1,
    )
    total_pages = first_pass.page_no()
    if total_pages <= 1:
        return bytes(first_pass.output())

    # 2. geçiş: 2+ sayfa olduğunda sağ alta "Sayfa X / Y" numarası ekle
    final_pass = _render_templated_cv_pdf(
        template=template,
        style=style,
        processed_photo=processed_photo,
        accent_color=accent_color,
        show_page_numbers=True,
        total_pages=total_pages,
    )
    return bytes(final_pass.output())
