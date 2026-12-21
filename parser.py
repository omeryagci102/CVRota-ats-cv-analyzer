import io
import os
import re
import time
import docx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
import pdfplumber
from PIL import Image

load_dotenv()

MAX_FILE_SIZE_MB = 10
MAX_PDF_PAGES = 5


def _clean_extracted_text(text: str) -> str:
    """PDF/DOCX kaynaklı görünmez boşlukları ve fazla satır sonlarını temizler."""
    if not text:
        return ""
    text = re.sub(r"[\u00a0\u200b\u202f]+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_image_bytes(
    image_bytes: bytes, mime_type: str = "image/png", retries: int = 3
) -> str:
    """
    Gemini Vision API kullanarak bir görseldeki tüm metni (OCR) çıkarır.
    503 (yoğunluk) ve 429 (rate limit) hatalarında artan bekleme ile yeniden dener.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "buraya_kendi_api_anahtarini_yapistir":
        return ""

    client = genai.Client(api_key=api_key)
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    (
                        "Bu görselde yer alan bir CV veya özgeçmiş metnini eksiksiz"
                        " ve birebir metne dök. Yorum ekleme, sadece görseldeki"
                        " metni düzenli şekilde döndür."
                    ),
                ],
            )
            return _clean_extracted_text(response.text) if response.text else ""
        except errors.APIError as e:
            if e.code in (429, 503) and attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            return ""
        except Exception:
            return ""
    return ""


def _extract_pdf_hyperlinks(pages) -> list:
    """PDF sayfalarındaki tıklanabilir (ikon veya metin içine gömülü) linkleri toplar."""
    found_links = set()
    for page in pages:
        try:
            links = page.hyperlinks or []
            for link in links:
                uri = link.get("uri") or ""
                if uri and ("linkedin.com" in uri.lower() or "github.com" in uri.lower() or "mailto:" in uri.lower()):
                    found_links.add(uri.replace("mailto:", "").strip())
        except Exception:
            continue
    return sorted(list(found_links))


def extract_text_from_pdf(uploaded_file) -> dict:
    """PDF'ten metin ve gömülü linkleri çıkarır; metin boşsa sayfaları OCR ile okur."""
    text_parts = []
    page_count = 0
    used_ocr = False

    try:
        file_bytes = uploaded_file.read()
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            page_count = len(pdf.pages)
            pages_to_read = pdf.pages[:MAX_PDF_PAGES]

            for page in pages_to_read:
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    text_parts.append(page_text.strip())

            # Tıklanabilir / ikon içine gömülü linkleri (LinkedIn, GitHub, mail) çek
            hidden_links = _extract_pdf_hyperlinks(pages_to_read)
            if hidden_links:
                text_parts.append("\n[Gömülü Bağlantılar]: " + " | ".join(hidden_links))

            # Eğer normal yolla metin okunamadıysa PDF resim/taranmış demektir -> OCR devreye girer
            if not "".join(text_parts).strip():
                used_ocr = True
                for page in pages_to_read:
                    page_img = page.to_image(resolution=150).original
                    img_byte_arr = io.BytesIO()
                    page_img.save(img_byte_arr, format="PNG")
                    ocr_text = extract_text_from_image_bytes(
                        img_byte_arr.getvalue(), "image/png"
                    )
                    if ocr_text:
                        text_parts.append(ocr_text)

        full_text = _clean_extracted_text("\n".join(text_parts))

        if not full_text:
            return {
                "success": False,
                "error": (
                    "PDF içinden metin okunamadı. API anahtarınızı kontrol edin"
                    " veya daha net bir dosya yükleyin."
                ),
                "text": "",
                "page_count": page_count,
                "word_count": 0,
            }

        return {
            "success": True,
            "error": None,
            "text": full_text,
            "page_count": page_count,
            "word_count": len(full_text.split()),
            "used_ocr": used_ocr,
        }

    except Exception as e:
        err_msg = str(e).lower()
        if "password" in err_msg or "encrypt" in err_msg:
            return {
                "success": False,
                "error": (
                    "Yüklediğiniz PDF şifre korumalı olduğu için okunamadı. "
                    "Lütfen şifresiz bir kopya yükleyin."
                ),
                "text": "",
                "page_count": 0,
                "word_count": 0,
            }
        return {
            "success": False,
            "error": f"PDF okunurken bir hata oluştu: {str(e)}",
            "text": "",
            "page_count": 0,
            "word_count": 0,
        }


def extract_text_from_docx(uploaded_file) -> dict:
    """Word (.docx) dosyasından üstbilgi/altbilgi, paragraf, tablo ve gömülü görsellerin metnini çıkarır."""
    try:
        document = docx.Document(uploaded_file)
        text_parts = []
        used_ocr = False

        # 1. Üstbilgi ve Altbilgi (Header / Footer)
        for section in document.sections:
            for header_para in section.header.paragraphs:
                if header_para.text.strip():
                    text_parts.append(header_para.text.strip())
            for footer_para in section.footer.paragraphs:
                if footer_para.text.strip():
                    text_parts.append(footer_para.text.strip())

        # 2. Paragrafları oku
        for para in document.paragraphs:
            if para.text.strip():
                text_parts.append(para.text.strip())

        # 3. Tabloları oku
        for table in document.tables:
            for row in table.rows:
                row_text = [
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                ]
                if row_text:
                    text_parts.append(" | ".join(row_text))

        # 4. Word içine gömülmüş anlamlı büyüklükteki görselleri OCR ile oku (küçük ikonları atla)
        for rel in document.part.rels.values():
            if "image" in rel.target_ref:
                img_bytes = rel.target_part.blob
                if len(img_bytes) < 5000:
                    continue
                mime = rel.target_part.content_type or "image/png"
                ocr_text = extract_text_from_image_bytes(img_bytes, mime)
                if ocr_text:
                    used_ocr = True
                    text_parts.append(ocr_text)

        full_text = _clean_extracted_text("\n".join(text_parts))

        if not full_text:
            return {
                "success": False,
                "error": "DOCX dosyası boş görünüyor veya metin okunamadı.",
                "text": "",
                "page_count": 0,
                "word_count": 0,
            }

        word_count = len(full_text.split())
        estimated_pages = max(1, (word_count + 449) // 450)

        return {
            "success": True,
            "error": None,
            "text": full_text,
            "page_count": estimated_pages,
            "word_count": word_count,
            "used_ocr": used_ocr,
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"DOCX okunurken bir hata oluştu: {str(e)}",
            "text": "",
            "page_count": 0,
            "word_count": 0,
        }


def extract_text_from_image(uploaded_file) -> dict:
    """Doğrudan yüklenen JPG/JPEG/PNG fotoğraflarını OCR ile metne çevirir."""
    try:
        image_bytes = uploaded_file.read()
        file_name = uploaded_file.name.lower()
        mime_type = (
            "image/jpeg"
            if (file_name.endswith(".jpg") or file_name.endswith(".jpeg"))
            else "image/png"
        )

        ocr_text = extract_text_from_image_bytes(image_bytes, mime_type)

        if not ocr_text:
            return {
                "success": False,
                "error": (
                    "Fotoğraftan metin okunamadı. Görsel çok bulanık olabilir"
                    " veya GEMINI_API_KEY eksik olabilir."
                ),
                "text": "",
                "page_count": 1,
                "word_count": 0,
            }

        return {
            "success": True,
            "error": None,
            "text": ocr_text,
            "page_count": 1,
            "word_count": len(ocr_text.split()),
            "used_ocr": True,
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Fotoğraf okunurken bir hata oluştu: {str(e)}",
            "text": "",
            "page_count": 0,
            "word_count": 0,
        }


def extract_text_from_cv(uploaded_file) -> dict:
    """Dosya boyutu kontrolü yapar ve uzantıya (.pdf, .docx, .png, .jpg, .jpeg) göre doğru okuyucuyu seçer."""
    # Dosya boyutu kontrolü
    file_size = getattr(uploaded_file, "size", 0)
    if file_size and file_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        return {
            "success": False,
            "error": (
                f"Dosya boyutu çok büyük (maksimum {MAX_FILE_SIZE_MB} MB). "
                "Lütfen daha küçük bir dosya yükleyin."
            ),
            "text": "",
            "page_count": 0,
            "word_count": 0,
        }

    file_name = uploaded_file.name.lower()

    if file_name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    elif file_name.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)
    elif file_name.endswith((".png", ".jpg", ".jpeg")):
        return extract_text_from_image(uploaded_file)
    else:
        return {
            "success": False,
            "error": (
                "Desteklenmeyen dosya formatı. Lütfen PDF, DOCX, PNG veya JPG"
                " yükleyin."
            ),
            "text": "",
            "page_count": 0,
            "word_count": 0,
        }
