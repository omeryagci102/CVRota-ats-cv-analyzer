import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()


def generate_with_retry(
    client, contents, config, model="gemini-3.5-flash-lite", retries=3
):
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            return response.text
        except errors.APIError as e:
            if e.code == 503 and attempt < retries - 1:
                time.sleep(2)
                continue
            raise e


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
                "GEMINI_API_KEY bulunamadı. Lütfen .env dosyanıza geçerli bir"
                " Gemini API anahtarı ekleyin."
            ),
        }

    try:
        client = genai.Client(api_key=api_key)

        job_context = (
            f"\n\nHEDEF İŞ İLANI:\n{job_desc}"
            if job_desc.strip()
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

        data = json.loads(response_text)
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
        for msg in chat_history[-6:]:
            role = "Aday" if msg["role"] == "user" else "İK Uzmanı"
            history_text += f"{role}: {msg['content']}\n"

        job_context = (
            f"\nHEDEF İŞ İLANI:\n{job_desc}"
            if job_desc.strip()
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
