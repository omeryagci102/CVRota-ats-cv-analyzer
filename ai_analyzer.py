import json
import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()


def generate_with_retry(
    client, contents, config, model="gemini-3.5-flash-lite", retries=3
):
    """503 (yoğunluk) ve 429 (rate limit) hatalarında artan bekleme ile yeniden dener."""
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            return response.text or ""
        except errors.APIError as e:
            if e.code in (429, 503) and attempt < retries - 1:
                time.sleep(2 * (attempt + 1))  # 2s, 4s...
                continue
            raise e


def _safe_parse_json(raw_text: str) -> dict:
    """Markdown kod bloklarını ve gereksiz metinleri temizleyip güvenli JSON parse eder."""
    if not raw_text:
        raise ValueError("Yapay zeka boş yanıt döndürdü.")

    cleaned = raw_text.strip()
    # Başındaki ve sonundaki ```json ... ``` bloklarını temizle
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Eğer metnin içinde başka yazı varsa ilk { ... } bloğunu ayıkla
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _normalize_ai_data(data: dict) -> dict:
    """Eksik veya yanlış tipte gelen JSON alanlarını arayüz ve PDF için güvenli hale getirir."""
    if not isinstance(data, dict):
        data = {}

    def _to_list(val):
        if isinstance(val, list):
            return val
        if isinstance(val, str) and val.strip():
            return [val.strip()]
        return []

    def _to_score(val, default=50):
        try:
            num = int(float(val))
            return max(0, min(100, num))
        except (TypeError, ValueError):
            return default

    raw_cats = data.get("category_scores")
    if not isinstance(raw_cats, dict):
        raw_cats = {}

    return {
        "ai_score": _to_score(data.get("ai_score"), 50),
        "verdict": str(data.get("verdict") or "Riskli"),
        "first_impression_6sec": str(data.get("first_impression_6sec") or ""),
        "summary": str(data.get("summary") or ""),
        "category_scores": {
            "role_fit": _to_score(raw_cats.get("role_fit"), 50),
            "impact_metrics": _to_score(raw_cats.get("impact_metrics"), 50),
            "ats_readability": _to_score(raw_cats.get("ats_readability"), 50),
            "clarity_structure": _to_score(
                raw_cats.get("clarity_structure"), 50
            ),
        },
        "red_flags": _to_list(data.get("red_flags")),
        "missing_skills": _to_list(data.get("missing_skills")),
        "keyword_bridge": [
            item
            for item in _to_list(data.get("keyword_bridge"))
            if isinstance(item, dict)
        ],
        "bullet_improvements": [
            item
            for item in _to_list(data.get("bullet_improvements"))
            if isinstance(item, dict)
        ],
        "interview_questions": [
            item
            for item in _to_list(data.get("interview_questions"))
            if isinstance(item, dict)
        ],
        "action_plan": _to_list(data.get("action_plan")),
    }


def analyze_cv_with_ai(
    cv_text: str,
    job_desc: str = "",
    seniority: str = "Genel / Belirtilmedi",
) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "buraya_kendi_api_anahtarini_yapistir":
        return {
            "success": False,
            "error": (
                "GEMINI_API_KEY bulunamadı. Lütfen .env veya Streamlit Secrets"
                " dosyanıza geçerli bir Gemini API anahtarı ekleyin."
            ),
        }

    try:
        client = genai.Client(api_key=api_key)

        job_context = (
            f"\n\nHEDEF İŞ İLANI:\n{job_desc}"
            if job_desc and job_desc.strip()
            else (
                "\n\n(Hedef iş ilanı verilmedi; genel bir Yönetim Bilişim"
                " Sistemleri / Yazılım / Veri pozisyonu standartlarına göre"
                " değerlendir.)"
            )
        )

        prompt = f"""
Sen 15+ yıl deneyimli kıdemli bir İK Yöneticisi (Talent Acquisition Lead) ve kurumsal ATS danışmanısın.
Aşağıdaki CV metnini, varsa hedef iş ilanını ve adayın deneyim seviyesini incele.
Değerlendirmeni tamamen dürüst, yapıcı, somut ve bir İK uzmanının gerçek eleme refleksleriyle yap.

ADAYIN HEDEF DENEYİM SEVİYESİ: {seniority}

Değerlendirme kuralları:
1. İlk 6 Saniye Testi: Bir İK uzmanı CV'ye baktığı ilk 6 saniyede ne hisseder? Net ve açık yaz.
2. Kırmızı Bayraklar: Varsa açıklanmamış boşluklar, görev tanımı gibi yazılmış pasif cümleler, abartılı/desteksiz iddialar, iletişim veya format sorunlarını belirt. Yoksa "Belirgin bir kırmızı bayrak tespit edilmedi." şeklinde tek maddelik olumlu not düş.
3. Alt Kırılım Puanları: Adayın seviyesine ({seniority}) göre adil puanla. Stajyerden 5 yıllık liderlik bekleme.
4. Mülakat Soruları: CV'deki dikkat çeken veya belirsiz noktalardan 3 adet gerçekçi mülakat sorusu çıkar ve neden sorulduğunu açıkla.
5. Anahtar Kelime Köprüsü: Eksik kritik kelimeleri CV'de nereye ve nasıl ekleyeceğini somut örnek cümlelerle göster.

Yanıtını SADECE geçerli bir JSON objesi olarak döndür. Başka hiçbir açıklama veya markdown ekleme.

JSON şeması tam olarak şöyle olmalı:
{{
  "ai_score": 0 ile 100 arasında tam sayı,
  "verdict": "Geçer" veya "Riskli" veya "Geçmez",
  "first_impression_6sec": "Bir İK'cının ilk 6 saniyede aklından geçen dürüst ve net değerlendirme (2 cümle)",
  "summary": "2-3 cümlelik net ve yapıcı genel değerlendirme",
  "category_scores": {{
    "role_fit": 0 ile 100 arasında tam sayı,
    "impact_metrics": 0 ile 100 arasında tam sayı,
    "ats_readability": 0 ile 100 arasında tam sayı,
    "clarity_structure": 0 ile 100 arasında tam sayı
  }},
  "red_flags": [
    "Varsa tespit edilen risk veya kırmızı bayrak 1",
    "Varsa tespit edilen risk veya kırmızı bayrak 2"
  ],
  "missing_skills": ["Eksik kritik yetkinlik 1", "Eksik kritik yetkinlik 2", "Eksik kritik yetkinlik 3"],
  "keyword_bridge": [
    {{
      "keyword": "Eksik anahtar kelime veya yetkinlik",
      "where_to_add": "CV'de eklenecek bölüm (Örn: Projeler / Deneyim / Özet)",
      "example_sentence": "CV'ye doğrudan eklenebilecek doğal örnek cümle"
    }}
  ],
  "bullet_improvements": [
    {{
      "original": "CV'deki zayıf veya genel bir cümle",
      "improved": "Aksiyon Fiili + Görev + Sayısal Sonuç formatında güçlendirilmiş hali",
      "reason": "Neden daha güçlü olduğu (1 kısa cümle)"
    }}
  ],
  "interview_questions": [
    {{
      "question": "Mülakatta sorulması muhtemel gerçekçi soru",
      "why_asked": "İK'cının bu soruyla neyi ölçmek istediği (1 kısa cümle)"
    }}
  ],
  "action_plan": [
    "Acil yapılması gereken 1. iyileştirme",
    "Acil yapılması gereken 2. iyileştirme",
    "Acil yapılması gereken 3. iyileştirme"
  ]
}}

CV METNİ:
{cv_text}
{job_context}
"""

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        )

        response_text = generate_with_retry(
            client=client,
            contents=prompt,
            config=config,
            model="gemini-3.5-flash-lite",
        )

        raw_data = _safe_parse_json(response_text)
        data = _normalize_ai_data(raw_data)
        return {"success": True, "data": data}

    except Exception as e:
        return {
            "success": False,
            "error": f"Yapay zeka analizi sırasında hata oluştu: {str(e)}",
        }


def ask_hr_assistant(
    cv_text: str,
    job_desc: str,
    seniority: str,
    user_question: str,
    chat_history: list,
) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "buraya_kendi_api_anahtarini_yapistir":
        return {
            "success": False,
            "error": "GEMINI_API_KEY bulunamadı.",
        }

    try:
        client = genai.Client(api_key=api_key)

        history_text = ""
        for msg in (chat_history or [])[-6:]:
            role = "Aday" if msg.get("role") == "user" else "İK Uzmanı"
            history_text += f"{role}: {msg.get('content', '')}\n"

        job_context = (
            f"\nHEDEF İŞ İLANI:\n{job_desc}"
            if job_desc and job_desc.strip()
            else "\n(Hedef iş ilanı verilmedi.)"
        )

        prompt = f"""
Sen 15+ yıl deneyimli kıdemli bir İK Yöneticisi ve Kariyer Danışmanısın.
Aşağıda bir adayın CV'si, hedef deneyim seviyesi ve varsa iş ilanı bulunuyor.
Adayın sorusuna doğrudan, net, profesyonel ve kopyalayıp kullanabileceği şekilde yanıt ver.
(Eğer ön yazı / cover letter veya LinkedIn metni istenirse doğrudan kullanıma hazır, samimi ama kurumsal bir metin üret.)

ADAYIN DENEYİM SEVİYESİ: {seniority}
{job_context}

CV METNİ:
{cv_text}

ÖNCEKİ SOHBET:
{history_text}

ADAYIN YENİ SORUSU:
{user_question}
"""

        config = types.GenerateContentConfig(temperature=0.5)
        answer = generate_with_retry(
            client=client,
            contents=prompt,
            config=config,
            model="gemini-3.5-flash-lite",
        )
        return {"success": True, "answer": answer}

    except Exception as e:
        return {
            "success": False,
            "error": f"Yanıt oluşturulurken hata oluştu: {str(e)}",
        }
def generate_ats_optimized_cv(
    cv_text: str,
    job_desc: str,
    seniority: str,
    ai_data: dict,
) -> dict:
    """
    Mevcut CV metnini ve analiz sonuçlarını kullanarak,
    tek sütunlu, temiz ve ATS uyumlu yeni bir CV taslağı üretir.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "buraya_kendi_api_anahtarini_yapistir":
        return {"success": False, "error": "GEMINI_API_KEY bulunamadı."}

    try:
        client = genai.Client(api_key=api_key)

        missing_skills = ", ".join(ai_data.get("missing_skills", []))
        bullet_notes = json.dumps(
            ai_data.get("bullet_improvements", []), ensure_ascii=False
        )
        kw_notes = json.dumps(
            ai_data.get("keyword_bridge", []), ensure_ascii=False
        )

        job_context = (
            f"\nHEDEF İŞ İLANI:\n{job_desc}"
            if job_desc and job_desc.strip()
            else "\n(Hedef iş ilanı verilmedi; genel rol standartlarına göre optimize et.)"
        )

        prompt = f"""
Sen kıdemli bir İK yöneticisi ve profesyonel CV yazarısın.
Aşağıdaki adayın mevcut CV'sini, ATS analiz notlarını ve varsa hedef iş ilanını kullanarak
baştan sona **ATS uyumlu, temiz, tek sütunlu ve profesyonel** bir CV metni oluştur.

KURALLAR:
1. Adayın gerçek bilgilerini (isim, iletişim, okul, şirket, proje adları, tarihler) ASLA uydurma veya değiştirme. Sadece eksik/zayıf anlatımı güçlendir.
2. Markdown başlıkları (#, ##), madde işaretleri (-) ve net bölüm başlıkları kullan:
   # AD SOYAD
   E-posta | Telefon | LinkedIn | GitHub | Şehir
   ## ÖZET
   ## EĞİTİM
   ## DENEYİM
   ## PROJELER
   ## YETKİNLİKLER
   ## SERTİFİKALAR (Varsa)
3. Zayıf cümleleri aksiyon fiili + görev + ölçülebilir sonuç (varsa) formatında yaz.
4. Sadece CV'de gerçekten karşılığı olabilecek doğal anahtar kelimeleri entegre et; yalan bilgi ekleme.
5. Açıklama, giriş veya kapanış cümlesi yazma. Sadece doğrudan kopyalanıp PDF'e basılacak CV metnini döndür.

HEDEF DENEYİM SEVİYESİ: {seniority}
{job_context}

ANALİZDE TESPİT EDİLEN EKSİK YETKİNLİKLER: {missing_skills}
GÜÇLENDİRİLEBİLECEK CÜMLE NOTLARI: {bullet_notes}
ANAHTAR KELİME ÖNERİLERİ: {kw_notes}

MEVCUT CV METNİ:
{cv_text}
"""

        config = types.GenerateContentConfig(temperature=0.35)
        cv_draft = generate_with_retry(
            client=client,
            contents=prompt,
            config=config,
            model="gemini-3.5-flash-lite",
        )
        return {"success": True, "cv_text": cv_draft.strip()}

    except Exception as e:
        return {
            "success": False,
            "error": f"CV taslağı oluşturulurken hata oluştu: {str(e)}",
        }
def extract_cv_to_template_json(
    cv_text: str,
    job_desc: str = "",
    seniority: str = "Genel / Belirtilmedi",
    ai_data: dict = None,
) -> dict:
    """
    CV metnini ve analiz notlarını okuyarak, şablonlu canlı CV editörüne
    doğrudan doldurulabilecek yapısal bir JSON objesi döndürür.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "buraya_kendi_api_anahtarini_yapistir":
        return {"success": False, "error": "GEMINI_API_KEY bulunamadı."}

    try:
        client = genai.Client(api_key=api_key)

        ai_notes = ""
        if ai_data and isinstance(ai_data, dict):
            missing = ", ".join(ai_data.get("missing_skills", []))
            improvements = json.dumps(
                ai_data.get("bullet_improvements", []), ensure_ascii=False
            )
            ai_notes = (
                f"\nANALİZDE TESPİT EDİLEN EKSİK YETKİNLİKLER: {missing}"
                f"\nGÜÇLENDİRME ÖNERİLERİ: {improvements}"
            )

        job_context = (
            f"\nHEDEF İŞ İLANI:\n{job_desc}"
            if job_desc and job_desc.strip()
            else ""
        )

        prompt = f"""
Sen kıdemli bir İK yöneticisi ve profesyonel CV editörüsün.
Aşağıdaki CV metnini oku, gerçek bilgileri (isim, iletişim, tarih, şirket, okul) ASLA uydurmadan
zayıf cümleleri aksiyon odaklı güçlendirerek tam olarak aşağıdaki JSON şemasına dönüştür.
Bilgi yoksa o alanı boş string "" veya boş liste [] bırak.
Yanıtını SADECE geçerli JSON olarak döndür.

JSON ŞEMASI:
{{
  "full_name": "Ad Soyad",
  "title": "Hedef Unvan / Pozisyon (ör: Yönetim Bilişim Sistemleri Öğrencisi / Veri Analisti)",
  "email": "e-posta",
  "phone": "telefon",
  "location": "Şehir, Ülke",
  "linkedin": "linkedin.com/in/...",
  "github": "github.com/...",
  "summary": "2-3 cümlelik güçlü, ATS uyumlu profesyonel özet",
  "skills": "Python, SQL, Excel, Veri Analizi, ...",
  "experience": [
    {{
      "role": "Pozisyon / Rol",
      "company": "Şirket / Kurum",
      "dates": "Tarih Aralığı",
      "bullets": "Her satıra bir madde olacak şekilde güçlendirilmiş açıklamalar"
    }}
  ],
  "education": [
    {{
      "degree": "Bölüm / Derece",
      "school": "Üniversite / Okul",
      "dates": "Tarih Aralığı",
      "details": "Varsa ortalama veya kısa not"
    }}
  ],
  "projects": [
    {{
      "name": "Proje Adı",
      "tech": "Kullanılan Teknolojiler",
      "description": "Kısa ve etki odaklı proje açıklaması"
    }}
  ],
  "certificates": "Her satıra bir sertifika veya eğitim"
}}

HEDEF SEVİYE: {seniority}
{job_context}
{ai_notes}

CV METNİ:
{cv_text}
"""

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        )

        raw_text = generate_with_retry(
            client=client,
            contents=prompt,
            config=config,
            model="gemini-3.5-flash-lite",
        )
        data = _safe_parse_json(raw_text)

        # Eksik alanlara karşı güvenli varsayılanlar
        template = {
            "full_name": str(data.get("full_name") or ""),
            "title": str(data.get("title") or ""),
            "email": str(data.get("email") or ""),
            "phone": str(data.get("phone") or ""),
            "location": str(data.get("location") or ""),
            "linkedin": str(data.get("linkedin") or ""),
            "github": str(data.get("github") or ""),
            "summary": str(data.get("summary") or ""),
            "skills": str(data.get("skills") or ""),
            "experience": data.get("experience")
            if isinstance(data.get("experience"), list)
            else [],
            "education": data.get("education")
            if isinstance(data.get("education"), list)
            else [],
            "projects": data.get("projects")
            if isinstance(data.get("projects"), list)
            else [],
            "certificates": str(data.get("certificates") or ""),
        }
        return {"success": True, "template": template}

    except Exception as e:
        return {
            "success": False,
            "error": f"CV şablona aktarılırken hata oluştu: {str(e)}",
        }
