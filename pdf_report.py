from fpdf import FPDF


def clean_text(text: str) -> str:
  """
    Standart PDF fontlarında (Helvetica) Türkçe karakter hatası almamak için
    özel karakterleri Latin karşılıklarına çevirir.
    """
  if not text:
    return ""
  replacements = {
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
  }
  for tr_char, en_char in replacements.items():
    text = text.replace(tr_char, en_char)
  return text.encode("latin-1", "replace").decode("latin-1")


def generate_pdf_report(
    final_score: int,
    rule_score: int,
    verdict: str,
    rule_result: dict,
    ai_result: dict = None,
) -> bytes:
  """Analiz sonuçlarını tek sayfalık temiz bir PDF raporuna dönüştürür."""
  pdf = FPDF()
  pdf.set_left_margin(12)
  pdf.set_right_margin(12)
  pdf.add_page()
  pdf.set_auto_page_break(auto=True, margin=15)

  # --- BAŞLIK ---
  pdf.set_fill_color(15, 23, 42)  # Koyu lacivert banner
  pdf.rect(0, 0, 210, 32, "F")
  pdf.set_text_color(255, 255, 255)
  pdf.set_font("Helvetica", "B", 18)
  pdf.set_xy(12, 9)
  pdf.cell(pdf.epw, 8, clean_text("Akilli ATS CV Analiz Raporu"), ln=True)
  pdf.set_font("Helvetica", "", 10)
  pdf.set_x(12)
  pdf.cell(
      pdf.epw,
      6,
      clean_text("Kural Tabanli + Yapay Zeka Degerlendirmesi"),
      ln=True,
  )

  # --- SKOR ÖZETİ ---
  pdf.ln(14)
  pdf.set_x(12)
  pdf.set_text_color(15, 23, 42)
  pdf.set_font("Helvetica", "B", 13)
  pdf.cell(pdf.epw, 8, clean_text("1. Genel Skor Ozeti"), ln=True)
  pdf.set_font("Helvetica", "", 11)
  pdf.set_x(12)
  pdf.cell(
      pdf.epw,
      7,
      clean_text(
          f"Genel ATS Skoru: {final_score} / 100   |   "
          f"Kural Skoru: {rule_score} / 100   |   "
          f"Durum: {verdict}"
      ),
      ln=True,
  )
  pdf.ln(3)

  # --- KURAL TABANLI KONTROLLER ---
  pdf.set_x(12)
  pdf.set_font("Helvetica", "B", 13)
  pdf.cell(pdf.epw, 8, clean_text("2. Kural Tabanli ATS Kontrolleri"), ln=True)
  pdf.set_font("Helvetica", "", 10)

  c = rule_result["contact"]
  f = rule_result["format"]
  s = rule_result["sections"]

  pdf.set_x(12)
  pdf.multi_cell(
      pdf.epw,
      6,
      clean_text(
          f"- E-posta: {'Var' if c['email'] else 'Eksik'}  |  "
          f"Telefon: {'Var' if c['phone'] else 'Eksik'}  |  "
          f"LinkedIn: {'Var' if c['linkedin'] else 'Eksik'}  |  "
          f"GitHub: {'Var' if c['github'] else 'Eksik'}"
      ),
  )
  pdf.set_x(12)
  pdf.multi_cell(
      pdf.epw,
      6,
      clean_text(
          f"- Kelime Sayisi: {f['word_count']} (Ideal: 150-950)  |  "
          f"Sayfa Sayisi: {f['page_count']} (Ideal: 1-2)"
      ),
  )
  if s["found"]:
    pdf.set_x(12)
    pdf.multi_cell(
        pdf.epw, 6, clean_text(f"- Bulunan Bolumler: {', '.join(s['found'])}")
    )
  if s["missing"]:
    pdf.set_x(12)
    pdf.multi_cell(
        pdf.epw, 6, clean_text(f"- Eksik Bolumler: {', '.join(s['missing'])}")
    )
  pdf.ln(3)

  # --- YAPAY ZEKA YORUMU (Varsa) ---
  if ai_result and ai_result.get("success"):
    data = ai_result["data"]

    pdf.set_x(12)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(pdf.epw, 8, clean_text("3. Yapay Zeka Degerlendirmesi"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(12)
    pdf.multi_cell(pdf.epw, 6, clean_text(data.get("summary", "")))
    pdf.ln(2)

    # Eksik Yetkinlikler
    missing_skills = data.get("missing_skills", [])
    if missing_skills:
      pdf.set_x(12)
      pdf.set_font("Helvetica", "B", 11)
      pdf.cell(pdf.epw, 7, clean_text("Eksik Kritik Yetkinlikler:"), ln=True)
      pdf.set_font("Helvetica", "", 10)
      for skill in missing_skills:
        pdf.set_x(12)
        pdf.multi_cell(pdf.epw, 6, clean_text(f"- {skill}"))
      pdf.ln(2)

    # Cümle Güçlendirme Önerileri
    improvements = data.get("bullet_improvements", [])
    if improvements:
      pdf.set_x(12)
      pdf.set_font("Helvetica", "B", 11)
      pdf.cell(pdf.epw, 7, clean_text("Guclendirilebilecek Cumleler:"), ln=True)
      pdf.set_font("Helvetica", "", 10)
      for item in improvements:
        pdf.set_x(12)
        pdf.multi_cell(
            pdf.epw, 6, clean_text(f"Mevcut: {item.get('original', '')}")
        )
        pdf.set_x(12)
        pdf.multi_cell(
            pdf.epw, 6, clean_text(f"Onerilen: {item.get('improved', '')}")
        )
        pdf.ln(2)

    # Acil Aksiyon Planı
    action_plan = data.get("action_plan", [])
    if action_plan:
      pdf.set_x(12)
      pdf.set_font("Helvetica", "B", 11)
      pdf.cell(pdf.epw, 7, clean_text("Acil Aksiyon Plani:"), ln=True)
      pdf.set_font("Helvetica", "", 10)
      for i, step in enumerate(action_plan, 1):
        pdf.set_x(12)
        pdf.multi_cell(pdf.epw, 6, clean_text(f"{i}. {step}"))

  return bytes(pdf.output())
