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


def analyze_cv_with_ai(cv_text: str, job_desc: str = "") -> dict:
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
Sen uzman bir İK yöneticisi ve kurumsal ATS (Applicant Tracking System) danışmanısın.
Aşağıdaki CV metnini ve varsa hedef iş ilanını incele.
Yanıtını SADECE geçerli bir JSON objesi olarak döndür. Başka hiçbir açıklama veya markdown ekleme.

JSON şeması tam olarak şöyle olmalı:
{{
  "ai_score": 0 ile 100 arasında tam sayı,
  "verdict": "Geçer" veya "Riskli" veya "Geçmez",
  "summary": "2-3 cümlelik net ve yapıcı genel değerlendirme",
  "missing_skills": ["Eksik kritik yetkinlik 1", "Eksik kritik yetkinlik 2", "Eksik kritik yetkinlik 3"],
  "bullet_improvements": [
    {{
      "original": "CV'deki zayıf veya genel bir cümle",
      "improved": "Aksiyon Fiili + Görev + Sayısal Sonuç formatında güçlendirilmiş hali",
      "reason": "Neden daha güçlü olduğu (1 kısa cümle)"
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
