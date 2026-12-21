import re

# Türkçe ve İngilizce sık kullanılan standart CV başlıkları
STANDARD_SECTIONS = {
    "Eğitim": ["eğitim", "egitim", "education", "öğrenim", "ogrenim", "akademik", "academic"],
    "Deneyim": [
        "deneyim",
        "iş deneyimi",
        "is deneyimi",
        "tecrübe",
        "tecrube",
        "experience",
        "staj",
        "internship",
        "work history",
    ],
    "Yetkinlikler": [
        "yetkinlik",
        "beceri",
        "yetenek",
        "skills",
        "teknik beceri",
        "technologies",
        "araçlar",
        "yetkinlikler",
    ],
    "Projeler": ["proje", "projects", "portföy", "portfolio"],
    "Sertifikalar": [
        "sertifika",
        "certificates",
        "certifications",
        "eğitimler",
        "kurslar",
        "courses",
    ],
}

# Eşleşme hesabında yok sayılacak yaygın Türkçe/İngilizce bağlaçlar
STOP_WORDS = {
    "ve", "ile", "için", "bir", "bu", "da", "de", "gibi", "olarak", "en",
    "çok", "veya", "olan", "the", "and", "for", "with", "that", "this",
    "from", "are", "was", "were", "have", "has", "will", "your", "you",
    "in", "on", "at", "to", "of", "a", "an", "is", "be", "as", "by", "or",
}


def _turkish_lower(text: str) -> str:
    """Türkçe büyük I ve İ harflerini doğru şekilde küçültür."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _detect_phone(text: str) -> bool:
    """PDF'lerdeki görünmez boşluklar ve farklı yazım formatlarına rağmen telefon numarasını yakalar."""
    if not text:
        return False

    # Görünmez/kırılmaz boşlukları (\u00a0, \u200b vb.) normal boşluğa çevir
    cleaned = re.sub(r"[\u00a0\u200b\u202f\t]+", " ", text)

    # 1. Hızlı Regex kontrolü (ülke kodu, parantez, tire, nokta, slash, boşluk destekli)
    pattern = r"(?:\+|00)?\d{1,3}?[\s\-\.\(\)/]*(?:\(?0?5\d{2}\)?[\s\-\.\)/]*\d{3}[\s\-\.\)/]*\d{2}[\s\-\.\)/]*\d{2})"
    if re.search(pattern, cleaned):
        return True

    # 2. Daha esnek aday taraması: rakam, boşluk ve ayraçlardan oluşan blokları çıkarıp sadece rakam sayısına bak
    candidates = re.findall(r"(?:\+|00)?[\d][\d\s\-\.\(\)/]{8,20}\d", cleaned)
    for cand in candidates:
        # Tarih aralıklarını (ör: 2020 - 2024) veya tekil yılları ele
        if re.fullmatch(r"\d{4}\s*[-–/]\s*\d{4}", cand.strip()):
            continue

        digits = re.sub(r"\D", "", cand)

        # Türkiye cep/sabit hat: 5xxxxxxxxx (10), 05xxxxxxxxx (11), 905xxxxxxxxx (12), 00905xxxxxxxxx (14)
        if re.fullmatch(r"(?:00)?90[2345]\d{9}", digits):
            return True
        if re.fullmatch(r"0[2345]\d{9}", digits):
            return True
        if re.fullmatch(r"5\d{9}", digits):
            return True
        # Genel uluslararası numara (10-15 hane, başında + varsa)
        if cand.strip().startswith("+") and 10 <= len(digits) <= 15:
            return True

    return False


def run_rule_checks(cv_text: str, page_count: int, job_desc: str = "") -> dict:
    cv_text = cv_text or ""
    # PDF kaynaklı görünmez boşlukları temizle
    normalized_text = re.sub(r"[\u00a0\u200b\u202f]+", " ", cv_text)
    text_lower = _turkish_lower(normalized_text)
    word_count = len(normalized_text.split())

    # 1. İletişim Bilgileri
    has_email = bool(
        re.search(
            r"[a-zA-Z0-9._%+-]+\s*@\s*[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
            normalized_text,
        )
    )
    has_phone = _detect_phone(normalized_text)
    has_linkedin = bool(re.search(r"linkedin\.com", text_lower))
    has_github = bool(re.search(r"github\.com", text_lower))

    # 2. Standart Bölüm Başlıkları Kontrolü
    found_sections = []
    missing_sections = []
    for section_name, keywords in STANDARD_SECTIONS.items():
        if any(kw in text_lower for kw in keywords):
            found_sections.append(section_name)
        else:
            missing_sections.append(section_name)

    # 3. Uzunluk / Sayfa Kontrolü
    length_ok = 150 <= word_count <= 950
    pages_ok = page_count <= 2

    # 4. İş İlanı ile Basit Anahtar Kelime Eşleşmesi
    matched_keywords = []
    missing_keywords = []
    keyword_match_rate = 0

    if job_desc and job_desc.strip():
        job_lower = _turkish_lower(job_desc)
        job_words = set(
            re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ0-9+#]{3,}\b", job_lower)
        )
        job_keywords = {w for w in job_words if w not in STOP_WORDS}

        cv_words = set(
            re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ0-9+#]{2,}\b", text_lower)
        )

        if job_keywords:
            matched_keywords = sorted(list(job_keywords.intersection(cv_words)))
            missing_keywords = sorted(list(job_keywords.difference(cv_words)))
            keyword_match_rate = int(
                (len(matched_keywords) / len(job_keywords)) * 100
            )

    # 5. Kural Tabanlı Puan Hesabı (0 - 100)
    score = 0
    if has_email:
        score += 10
    if has_phone:
        score += 10
    if has_linkedin:
        score += 10
    if has_github:
        score += 5
    if length_ok:
        score += 10
    if pages_ok:
        score += 10

    # Bölüm puanı (en fazla 20 puan)
    score += min(20, len(found_sections) * 5)

    # İş ilanı girildiyse anahtar kelime uyumu (25 puan)
    if job_desc and job_desc.strip():
        score += int(keyword_match_rate * 0.25)
    else:
        score = int((score / 75) * 100)

    score = min(100, score)

    return {
        "score": score,
        "contact": {
            "email": has_email,
            "phone": has_phone,
            "linkedin": has_linkedin,
            "github": has_github,
        },
        "sections": {
            "found": found_sections,
            "missing": missing_sections,
        },
        "format": {
            "word_count": word_count,
            "length_ok": length_ok,
            "page_count": page_count,
            "pages_ok": pages_ok,
        },
        "keywords": {
            "match_rate": keyword_match_rate,
            "matched": matched_keywords[:15],
            "missing": missing_keywords[:15],
        },
    }
