import re

# Türkçe ve İngilizce sık kullanılan standart bölüm başlıkları
SECTION_PATTERNS = {
    "Özet / Hakkımda": r"\b(özet|hakkımda|profil|summary|about|objective|kariyer hedefi)\b",
    "Deneyim": r"\b(deneyim|iş deneyimi|tecrübe|staj|experience|work history|employment)\b",
    "Eğitim": r"\b(eğitim|öğrenim|education|academic)\b",
    "Yetkinlikler / Beceriler": r"\b(yetkinlik|beceri|yetenek|teknik|skills|technologies|tools)\b",
    "Projeler": r"\b(proje|projects|portfolio|portfolyo)\b",
    "Sertifikalar / Kurslar": r"\b(sertifika|kurs|eğitimler|certificates|certifications|courses)\b",
}

# Güçlü aksiyon fiilleri (TR + EN)
STRONG_ACTION_VERBS = [
    "geliştirdim", "tasarladım", "oluşturdum", "analiz ettim", "otomatize ettim",
    "artırdım", "azalttım", "yönettim", "liderlik ettim", "optimize ettim",
    "kurdum", "yayınladım", "raporladım", "iyileştirdim", "gerçekleştirdim",
    "developed", "designed", "built", "created", "analyzed", "automated",
    "increased", "reduced", "improved", "managed", "led", "optimized",
    "implemented", "launched", "delivered", "achieved",
]

# Zayıf / pasif ifadeler ve kanıtsız klişeler (TR + EN)
WEAK_AND_CLICHE_PHRASES = [
    "yardımcı oldum", "görev aldım", "sorumluydum", "çalıştım", "destek verdim",
    "takım oyuncusu", "dinamik", "iletişimi güçlü", "sorumluluk sahibi",
    "detaycı", "hızlı öğrenen", "stres altında çalışabilen",
    "responsible for", "assisted with", "helped with", "team player",
    "hard working", "hardworking", "fast learner", "detail oriented",
]

# Anahtar kelime çıkarımında elenecek genel bağlaç / dolgu kelimeler
STOP_WORDS = {
    "ve", "ile", "bir", "için", "olan", "olarak", "gibi", "daha", "çok", "en",
    "bu", "şu", "o", "da", "de", "mi", "mu", "ne", "ya", "veya", "ancak",
    "fakat", "ama", "hem", "her", "tüm", "bütün", "kendi", "yıl", "ay", "gün",
    "iş", "çalışma", "ekip", "takım", "konusunda", "sahip", "tercihen",
    "derecede", "bilgisi", "deneyimi", "the", "and", "for", "with", "that",
    "this", "from", "have", "will", "your", "are", "you", "our", "all",
    "not", "but", "can", "who", "has", "been", "more", "about", "into",
}


def _extract_keywords(text: str) -> list:
    """İş ilanından anlamlı teknik ve rol bazlı anahtar kelimeleri ayıklar."""
    words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9+#.-]{3,}", text.lower())
    freq = {}
    for w in words:
        w_clean = w.strip(".,;:!?()-'\"")
        if len(w_clean) >= 3 and w_clean not in STOP_WORDS and not w_clean.isdigit():
            freq[w_clean] = freq.get(w_clean, 0) + 1
    # En sık geçen ilk 20 kelimeyi döndür
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in sorted_words[:20]]


def run_rule_checks(cv_text: str, page_count: int = 1, job_desc: str = "") -> dict:
    """
    CV metni üzerinde gelişmiş kural tabanlı ATS kontrollerini çalıştırır.
    """
    text_lower = (cv_text or "").lower()
    words = text_lower.split()
    word_count = len(words)

    # 1. İletişim Bilgileri Kontrolü
    has_email = bool(re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", cv_text))
    has_phone = bool(re.search(r"(\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{2,4}[\s.-]?\d{2,4}", cv_text))
    has_linkedin = "linkedin" in text_lower
    has_github = "github" in text_lower

    contact_score = (
        (8 if has_email else 0)
        + (7 if has_phone else 0)
        + (5 if has_linkedin else 0)
        + (3 if has_github else 0)
    )  # Maks: 23

    # 2. Biçim ve Uzunluk Kontrolü
    length_ok = 150 <= word_count <= 950
    pages_ok = 1 <= page_count <= 2
    format_score = (8 if length_ok else 3) + (7 if pages_ok else 2)  # Maks: 15

    # 3. Standart Bölüm Başlıkları
    found_sections = []
    missing_sections = []
    for section_name, pattern in SECTION_PATTERNS.items():
        if re.search(pattern, text_lower):
            found_sections.append(section_name)
        else:
            missing_sections.append(section_name)

    section_score = int((len(found_sections) / len(SECTION_PATTERNS)) * 22)  # Maks: 22

    # 4. Ölçülebilir Etki (Sayı / Metrik) Taraması
    metric_matches = re.findall(
        r"(%\s?\d+|\d+\s?%|\d+\s?(?:tl|usd|eur|\$|€|k|m|kat|x)\b|\b\d+\+\b)",
        text_lower,
    )
    metric_count = len(metric_matches)
    if metric_count >= 5:
        metric_score = 10
    elif metric_count >= 2:
        metric_score = 7
    elif metric_count == 1:
        metric_score = 4
    else:
        metric_score = 0

    # 5. Güçlü Aksiyon Fiilleri Taraması
    found_verbs = sorted(set(v for v in STRONG_ACTION_VERBS if v in text_lower))
    verb_count = len(found_verbs)
    if verb_count >= 5:
        verb_score = 10
    elif verb_count >= 3:
        verb_score = 7
    elif verb_count >= 1:
        verb_score = 4
    else:
        verb_score = 0

    # 6. Zayıf / Pasif İfadeler & Klişeler Taraması
    found_weak = sorted(set(p for p in WEAK_AND_CLICHE_PHRASES if p in text_lower))
    weak_penalty = min(8, len(found_weak) * 2)

    # 7. İş İlanı Anahtar Kelime Eşleşmesi (Maks: 20)
    matched_kw = []
    missing_kw = []
    match_rate = 0
    if job_desc and job_desc.strip():
        target_keywords = _extract_keywords(job_desc)
        for kw in target_keywords:
            if kw in text_lower:
                matched_kw.append(kw)
            else:
                missing_kw.append(kw)
        if target_keywords:
            match_rate = int((len(matched_kw) / len(target_keywords)) * 100)
        keyword_score = int((match_rate / 100) * 20)
    else:
        # İş ilanı verilmediyse diğer puanlardan oranlayarak adil puan ver
        base_ratio = (contact_score + format_score + section_score + metric_score + verb_score) / 80
        keyword_score = int(base_ratio * 20)

    total_score = contact_score + format_score + section_score + metric_score + verb_score + keyword_score - weak_penalty
    total_score = max(0, min(100, int(total_score)))

    return {
        "score": total_score,
        "contact": {
            "email": has_email,
            "phone": has_phone,
            "linkedin": has_linkedin,
            "github": has_github,
        },
        "format": {
            "word_count": word_count,
            "length_ok": length_ok,
            "page_count": page_count,
            "pages_ok": pages_ok,
        },
        "sections": {
            "found": found_sections,
            "missing": missing_sections,
        },
        "keywords": {
            "matched": matched_kw,
            "missing": missing_kw,
            "match_rate": match_rate,
        },
        "impact": {
            "metric_count": metric_count,
            "metric_samples": metric_matches[:6],
            "action_verbs": found_verbs[:8],
            "action_verb_count": verb_count,
            "weak_phrases": found_weak,
        },
    }
