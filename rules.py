import re

# Türkçe ve İngilizce sık kullanılan standart CV başlıkları
STANDARD_SECTIONS = {
    "Eğitim": ["eğitim", "education", "öğrenim", "akademik"],
    "Deneyim": [
        "deneyim",
        "iş deneyimi",
        "tecrübe",
        "experience",
        "staj",
        "internship",
    ],
    "Yetkinlikler": [
        "yetkinlik",
        "beceri",
        "yetenek",
        "skills",
        "teknik beceri",
        "technologies",
    ],
    "Projeler": ["proje", "projects"],
    "Sertifikalar": ["sertifika", "certificates", "eğitimler", "kurslar"],
}

# Eşleşme hesabında yok sayılacak yaygın Türkçe/İngilizce bağlaçlar
STOP_WORDS = {
    "ve",
    "ile",
    "için",
    "bir",
    "bu",
    "da",
    "de",
    "gibi",
    "olarak",
    "en",
    "çok",
    "veya",
    "olan",
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "will",
    "your",
    "you",
    "in",
    "on",
    "at",
    "to",
    "of",
    "a",
    "an",
}


def run_rule_checks(cv_text: str, page_count: int, job_desc: str = "") -> dict:
  text_lower = cv_text.lower()
  word_count = len(cv_text.split())

  # 1. İletişim Bilgileri (Regex)
  has_email = bool(
      re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", cv_text)
  )
  has_phone = bool(
        re.search(
            r"(\+?\d{1,3}[\s\-\.\(\)]*)?(\(?0?5\d{2}\)?[\s\-\.]*\d{3}[\s\-\.]*\d{2}[\s\-\.]*\d{2})",
            cv_text,
        )
        or re.search(
            r"(\+?\d{1,3}[\s\-\.]*)?\(?\d{3}\)?[\s\-\.]*\d{3}[\s\-\.]*\d{4}",
            cv_text,
        )
    )

  has_linkedin = "linkedin.com" in text_lower
  has_github = "github.com" in text_lower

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

  if job_desc.strip():
    job_words = set(re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ0-9+#]{3,}\b", job_desc.lower()))
    job_keywords = {w for w in job_words if w not in STOP_WORDS}

    cv_words = set(re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ0-9+#]{2,}\b", text_lower))

    if job_keywords:
      matched_keywords = sorted(list(job_keywords.intersection(cv_words)))
      missing_keywords = sorted(list(job_keywords.difference(cv_words)))
      keyword_match_rate = int((len(matched_keywords) / len(job_keywords)) * 100)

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
  if job_desc.strip():
    score += int(keyword_match_rate * 0.25)
  else:
    # İş ilanı girilmediyse diğer puanları 100'e oranla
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
