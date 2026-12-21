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
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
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
        "rewritten_summary": str(data.get("rewritten_summary") or ""),
        "strengths": _to_list(data.get("strengths")),
        "role_matches": [
            item
            for item in _to_list(data.get("role_matches"))
            if isinstance(item, dict)
        ],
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
            f"HEDEF İŞ İLANI:\n{job_desc}"
            if job_desc and job_desc.strip()
            else (
                "Hedef iş ilanı verilmedi; genel sektör standartlarına göre"
                " değerlendir."
            )
        )

        prompt = f"""
Sen 15+ yıl deneyimli kıdemli bir İK Direktörü ve ATS (Aday Takip Sistemi) uzmanısın.
Aşağıdaki CV'yi hedef deneyim seviyesine ({seniority}) göre adil, gerçekçi ve yapıcı şekilde değerlendir.
{job_context}

Yanıtını SADECE aşağıdaki JSON şemasına birebir uyan geçerli bir JSON olarak döndür:
{{
  "ai_score": 0 ile 100 arası tam sayı,
  "verdict": "Geçer" veya "Riskli" veya "Geçmez",
  "first_impression_6sec": "Bir İK'cının CV'ye ilk 6 saniyede baktığında hissettiği net izlenim (2 cümle)",
  "summary": "Genel değerlendirme özeti (2-3 cümle)",
  "rewritten_summary": "Adayın CV'sinin en üstüne doğrudan kopyalayıp yapıştırabileceği, ATS uyumlu, güçlü 2-3 cümlelik hazır yeni profesyonel özet",
  "strengths": [
    "CV'nin en güçlü 1. yönü (neden etkili olduğuyla)",
    "CV'nin en güçlü 2. yönü",
    "CV'nin en güçlü 3. yönü"
  ],
  "role_matches": [
    {{"role": "En uygun 1. pozisyon", "match_percent": 85, "reason": "Kısa gerekçe"}},
    {{"role": "En uygun 2. pozisyon", "match_percent": 76, "reason": "Kısa gerekçe"}},
    {{"role": "En uygun 3. pozisyon", "match_percent": 68, "reason": "Kısa gerekçe"}}
  ],
  "category_scores": {{
    "role_fit": 0-100,
    "impact_metrics": 0-100,
    "ats_readability": 0-100,
    "clarity_structure": 0-100
  }},
  "red_flags": ["Dikkat çeken risk veya kırmızı bayrak 1", "Risk 2"],
  "missing_skills": ["Eksik kritik yetkinlik 1", "Eksik 2"],
  "keyword_bridge": [
    {{
      "keyword": "eksik anahtar kelime",
      "where_to_add": "Hangi bölüme eklenmeli (ör: Projeler / Yetkinlikler)",
      "example_sentence": "Adayın CV'sine doğrudan ekleyebileceği gerçekçi örnek cümle"
    }}
  ],
  "bullet_improvements": [
    {{
      "original": "CV'deki zayıf/pasif cümle",
      "improved": "STAR formatında (Aksiyon + Yöntem + Sayısal Sonuç) güçlendirilmiş yeni cümle",
      "reason": "Neden daha etkili olduğu"
    }}
  ],
  "interview_questions": [
    {{
      "question": "Bu CV'ye göre mülakatta sorulması muhtemel teknik veya davranışsal soru",
      "why_asked": "İK'cının bu soruyla neyi ölçmek istediği"
    }}
  ],
  "action_plan": [
    "[Kritik - Yüksek Etki] Yapılması gereken 1. adım",
    "[Orta - Hızlı Kazanım] Yapılması gereken 2. adım",
    "[İyileştirme - Bonus] Yapılması gereken 3. adım"
  ]
}}

CV METNİ:
{cv_text}
"""

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
            seed=42,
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


def run_mock_interview_turn(
    cv_text: str,
    job_desc: str,
    seniority: str,
    interview_type: str,
    interviewer_style: str,
    total_questions: int,
    question_index: int,
    history: list,
    user_answer: str = "",
) -> dict:
    """
    Gerçekçi çok turlu mülakat simülasyonu için tek bir adım çalıştırır.
    - question_index == 0 ve user_answer == "" ise ilk soruyu üretir.
    - Diğer durumlarda adayın son cevabını puanlar (0-100), kısa bir İK
      geri bildirimi yazar ve bir sonraki soruyu (veya takip sorusunu) sorar.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "buraya_kendi_api_anahtarini_yapistir":
        return {"success": False, "error": "GEMINI_API_KEY bulunamadı."}

    try:
        client = genai.Client(api_key=api_key)

        transcript_lines = []
        for h in history:
            role_label = (
                "İK / Mülakatçı" if h.get("role") == "interviewer" else "Aday"
            )
            transcript_lines.append(f"{role_label}: {h.get('content', '')}")
        transcript_text = (
            "\n".join(transcript_lines)
            if transcript_lines
            else "(Mülakat yeni başlıyor.)"
        )

        is_first = question_index == 0 and not user_answer.strip()
        is_last_answer = (
            question_index >= total_questions and bool(user_answer.strip())
        )

        job_block = (
            f"\nHEDEF İŞ İLANI:\n{job_desc[:2000]}"
            if job_desc and job_desc.strip()
            else "\n(Hedef iş ilanı verilmedi; CV ve seviyeye göre genel sektör standardı kullan.)"
        )

        if is_first:
            task_instruction = (
                "Mülakatı profesyonel, doğal ve gerçekçi bir selamlama ile başlat "
                "ve adaya 1. soruyu sor. 'evaluation' alanını null bırak."
            )
        elif is_last_answer:
            task_instruction = (
                "Aday son soruya cevap verdi. Bu cevabı 0-100 arasında puanla, "
                "kısa ama keskin bir geri bildirim yaz ve mülakatı nazikçe sonlandır. "
                "'next_question' alanını boş string \"\" bırak."
            )
        else:
            task_instruction = (
                f"Aday {question_index}. soruya cevap verdi. Önce cevabı 0-100 arasında "
                "puanla ve gerçekçi bir İK koçu geri bildirimi ver (neyi iyi yaptı, "
                "hangi somut detayı kaçırdı). Ardından mülakat akışına göre "
                f"{question_index + 1}. soruyu (gerekirse önceki cevaba bağlı doğal "
                "bir takip sorusu dahil ederek) sor."
            )

        prompt = f"""
Sen gerçek bir şirkette görev yapan kıdemli bir mülakatçısın.
- Mülakat Türü: {interview_type}
- Mülakatçı Tavrı / Zorluk: {interviewer_style}
- Aday Seviyesi: {seniority}
- Toplam Soru Sayısı: {total_questions}
{job_block}

ADAYIN CV ÖZETİ:
{cv_text[:2800]}

ŞU ANA KADARKİ MÜLAKAT DİYALOĞU:
{transcript_text}

{f'ADAYIN SON CEVABI:{chr(10)}{user_answer}' if user_answer.strip() else ''}

GÖREVİN:
{task_instruction}

Yanıtını SADECE aşağıdaki JSON şemasına birebir uyan geçerli bir JSON olarak döndür:
{{
  "interviewer_message": "Mülakatçının adaya doğrudan söylediği doğal Türkçe cümle (selamlama/geçiş + varsa soru).",
  "next_question": "Sorulan yeni sorunun kendisi (son cevapsa boş string).",
  "evaluation": {{
    "score": 0 ile 100 arası tam sayı,
    "strength": "Cevaptaki en güçlü nokta (1 cümle)",
    "missing": "Cevapta eksik kalan kritik nokta (1 cümle)",
    "better_tip": "STAR formatında daha güçlü nasıl cevaplanabilirdi (1-2 cümle)"
  }} veya ilk soruysa null
}}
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
        return {"success": True, "data": data}

    except Exception as e:
        return {
            "success": False,
            "error": f"Mülakat adımı çalıştırılamadı: {str(e)}",
        }


def generate_mock_interview_report(
    cv_text: str,
    job_desc: str,
    seniority: str,
    interview_type: str,
    evaluations: list,
    history: list,
) -> dict:
    """
    Tamamlanan mülakatın tüm soru-cevaplarını ve puanlarını okuyarak
    kapsamlı bir final mülakat karnesi üretir.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "buraya_kendi_api_anahtarini_yapistir":
        return {"success": False, "error": "GEMINI_API_KEY bulunamadı."}

    try:
        client = genai.Client(api_key=api_key)

        transcript_text = "\n".join(
            f"{'Mülakatçı' if h.get('role') == 'interviewer' else 'Aday'}: {h.get('content', '')}"
            for h in history
        )
        scores = [
            int(e.get("score", 0)) for e in evaluations if isinstance(e, dict)
        ]
        avg_score = int(sum(scores) / max(1, len(scores))) if scores else 0

        prompt = f"""
Sen 15+ yıl deneyimli bir İK Direktörüsün. Tamamlanan bu mülakatı değerlendirip
adaya profesyonel bir final mülakat karnesi hazırla.

- Seviye: {seniority}
- Mülakat Türü: {interview_type}
- Adayın Anlık Ortalama Puanı: {avg_score} / 100
{f'HEDEF İŞ İLANI:{chr(10)}{job_desc[:1500]}' if job_desc and job_desc.strip() else ''}

MÜLAKAT DİYALOG KAYDI:
{transcript_text}

Yanıtını SADECE aşağıdaki geçerli JSON şemasında döndür:
{{
  "overall_score": {avg_score},
  "decision": "Güçlü Olumlu" veya "Olumlu" veya "Kararsız" veya "Geliştirilmeli",
  "executive_summary": "Adayın mülakat performansına dair 2-3 cümlelik net yönetici özeti.",
  "criteria": {{
    "communication": 0-100,
    "technical_depth": 0-100,
    "star_structure": 0-100,
    "role_fit": 0-100
  }},
  "top_strengths": ["Güçlü yön 1", "Güçlü yön 2", "Güçlü yön 3"],
  "improvement_areas": ["Geliştirilecek alan 1", "Geliştirilecek alan 2"],
  "next_prep_step": "Bir sonraki gerçek mülakattan önce yapması gereken en kritik 1 çalışma önerisi"
}}
"""
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        )
        raw_text = generate_with_retry(
            client=client,
            contents=prompt,
            config=config,
            model="gemini-3.5-flash-lite",
        )
        data = _safe_parse_json(raw_text)
        return {"success": True, "report": data}

    except Exception as e:
        return {
            "success": False,
            "error": f"Mülakat karnesi oluşturulamadı: {str(e)}",
        }
import io
from gtts import gTTS


def text_to_speech_bytes(text: str, lang: str = "tr") -> bytes | None:
    """Verilen metni gTTS ile Türkçe sese (MP3 byte) çevirir."""
    if not text or not text.strip():
        return None
    try:
        # Çok uzun markdown işaretlerini temizle
        clean_text = re.sub(r"[#*_`>]", "", text).strip()
        tts = gTTS(text=clean_text, lang=lang)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp.read()
    except Exception:
        return None


def transcribe_audio_with_gemini(
    audio_bytes: bytes, mime_type: str = "audio/wav"
) -> dict:
    """
    Streamlit st.audio_input'tan gelen ses kaydını Gemini API ile
    doğrudan Türkçe metne çevirir.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "buraya_kendi_api_anahtarini_yapistir":
        return {"success": False, "error": "GEMINI_API_KEY bulunamadı."}

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=mime_type,
                ),
                (
                    "Bu ses kaydını kelimesi kelimesine Türkçe metne dök. "
                    "Başka hiçbir açıklama, başlık veya yorum ekleme; sadece "
                    "söylenen cümleyi döndür."
                ),
            ],
        )
        text = (response.text or "").strip()
        if not text:
            return {
                "success": False,
                "error": "Ses kaydından anlaşılır bir metin çıkarılamadı.",
            }
        return {"success": True, "text": text}
    except Exception as e:
        return {
            "success": False,
            "error": f"Ses yazıya çevrilirken hata oluştu: {str(e)}",
        }

