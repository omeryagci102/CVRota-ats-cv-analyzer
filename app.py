import base64
import html
import os
import re
from ai_analyzer import (
    analyze_cv_with_ai,
    ask_hr_assistant,
    extract_cv_to_template_json,
    generate_mock_interview_report,
    run_mock_interview_turn,
    text_to_speech_bytes,
    transcribe_audio_with_gemini,
)
from parser import extract_text_from_cv
from pdf_report import (
    generate_pdf_report,
    generate_templated_cv_pdf,
    prepare_cv_photo_bytes,
)
import plotly.graph_objects as go
from rules import run_rule_checks
import streamlit as st
import streamlit.components.v1 as components
import streamlit_analytics2 as streamlit_analytics

st.set_page_config(
    page_title="Ücretsiz ATS CV Kontrol & Analiz | AI Resume Checker",
    page_icon="favicon.png",
    layout="wide",
)

# --- BASİT ZİYARETÇİ VE TIKLAMA TAKİBİ ---
_analytics_pw = os.getenv("ANALYTICS_PASSWORD")
if not _analytics_pw:
    try:
        _analytics_pw = st.secrets.get("ANALYTICS_PASSWORD")
    except Exception:
        _analytics_pw = None

_analytics_file = "analytics.json"
_load_json = _analytics_file if os.path.exists(_analytics_file) else None

with streamlit_analytics.track(
    unsafe_password=_analytics_pw,
    load_from_json=_load_json,
    save_to_json=_analytics_file,
):
    # --- DİL SEÇİCİ (TR / EN) ---
    if "lang" not in st.session_state:
        st.session_state["lang"] = "tr"

    _, lang_col = st.columns([4, 2])
    with lang_col:
        selected_lang = st.radio(
            "Dil / Language",
            options=["tr", "en"],
            format_func=lambda x: "🇹🇷 TR" if x == "tr" else "🇬🇧 EN",
            horizontal=True,
            label_visibility="collapsed",
            index=0 if st.session_state["lang"] == "tr" else 1,
        )
        if selected_lang != st.session_state["lang"]:
            st.session_state["lang"] = selected_lang
            st.rerun()

    LANG = st.session_state["lang"]

    def t(tr_text: str, en_text: str) -> str:
        """Seçili dile göre Türkçe veya İngilizce metin döndürür."""
        return tr_text if LANG == "tr" else en_text

    @st.cache_data(show_spinner=False, ttl=3600)
    def cached_analyze_cv_with_ai(
        cv_text: str, job_desc: str, seniority: str, lang: str = "tr"
    ):
        """Aynı CV + iş ilanı + seviye + dil için 1 saat boyunca birebir aynı AI sonucunu döndürür."""
        return analyze_cv_with_ai(
            cv_text=cv_text,
            job_desc=job_desc,
            seniority=seniority,
            lang=lang,
        )

    def create_ats_radar_chart(rule_result: dict, ai_score: int, has_job_desc: bool):
        """4 temel ATS kriterini 0-100 arasında hesaplayıp Plotly Radar grafiği döndürür."""
        c = rule_result["contact"]
        f = rule_result["format"]
        contact_points = (
            (25 if c["email"] else 0)
            + (25 if c["phone"] else 0)
            + (20 if c["linkedin"] else 0)
            + (10 if c["github"] else 0)
            + (10 if f["length_ok"] else 0)
            + (10 if f["pages_ok"] else 0)
        )

        total_sections = len(rule_result["sections"]["found"]) + len(
            rule_result["sections"]["missing"]
        )
        section_points = int(
            (len(rule_result["sections"]["found"]) / max(1, total_sections)) * 100
        )

        if has_job_desc:
            keyword_points = rule_result["keywords"]["match_rate"]
        else:
            keyword_points = int((contact_points + section_points) / 2)

        ai_points = ai_score

        categories = [
            t("İletişim & Format", "Contact & Format"),
            t("Bölüm Tamamlığı", "Section Completeness"),
            t("Anahtar Kelime Uyumu", "Keyword Match"),
            t("AI Etki / Cümle Gücü", "AI Impact & Clarity"),
        ]
        values = [contact_points, section_points, keyword_points, ai_points]

        categories_closed = categories + [categories[0]]
        values_closed = values + [values[0]]

        fig = go.Figure()

        fig.add_trace(
            go.Scatterpolar(
                r=values_closed,
                theta=categories_closed,
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.25)",
                line=dict(color="#2563EB", width=3),
                marker=dict(size=7, color="#3B82F6"),
                name=t("ATS Profiliniz", "Your ATS Profile"),
            )
        )

        fig.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    tickfont=dict(size=10),
                    gridcolor="rgba(148, 163, 184, 0.3)",
                ),
                angularaxis=dict(
                    gridcolor="rgba(148, 163, 184, 0.3)",
                ),
            ),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=40, r=40, t=30, b=30),
            height=340,
        )

        return fig

    def render_keyword_badges(keywords: list, badge_type: str = "matched") -> str:
        """Anahtar kelimeleri yeşil (eşleşen) veya kırmızı (eksik) HTML rozetleri olarak döndürür."""
        if not keywords:
            return ""
        if badge_type == "matched":
            bg = "rgba(16, 185, 129, 0.16)"
            border = "rgba(16, 185, 129, 0.45)"
            color = "#10B981"
            icon = "✓ "
        else:
            bg = "rgba(239, 68, 68, 0.16)"
            border = "rgba(239, 68, 68, 0.45)"
            color = "#EF4444"
            icon = "✕ "

        chips = "".join(
            f'<span style="display:inline-block; background:{bg}; border:1px solid {border}; '
            f'color:{color}; padding:4px 10px; border-radius:999px; font-size:0.84rem; '
            f'font-weight:600; margin:3px 6px 3px 0;">{icon}{html.escape(str(kw))}</span>'
            for kw in keywords
        )
        return f'<div style="display:flex; flex-wrap:wrap; margin-top:4px; margin-bottom:10px;">{chips}</div>'

    def _tr_upper(text: str) -> str:
        """Türkçe kurallara uygun büyük harf dönüşümü (i -> İ, ı -> I)."""
        if not text:
            return ""
        return str(text).replace("i", "İ").replace("ı", "I").upper()

    def _detect_img_mime(data: bytes) -> str:
        """Görsel baytlarından doğru MIME türünü (PNG/JPEG/WEBP) döndürür."""
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            return "image/webp"
        return "image/png"

    def _esc(val) -> str:
        """Metindeki HTML özel karakterlerini güvenli hale getirir."""
        return html.escape(str(val or "").strip())

    def _blend_hex_with_white(hex_color: str, ratio: float) -> str:
        """pdf_report.py içindeki etiket (pill) renk karışımının birebir aynısını üretir."""
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        nr = int(r * ratio + 255 * (1 - ratio))
        ng = int(g * ratio + 255 * (1 - ratio))
        nb = int(b * ratio + 255 * (1 - ratio))
        return f"#{nr:02X}{ng:02X}{nb:02X}"

    def build_cv_a4_preview_html(
        template: dict,
        style: str = "Modern Klasik",
        color_name: str = "Lacivert",
        photo_bytes: bytes = None,
    ) -> str:
        """
        Seçilen şablon, renk paleti, fotoğraf ve form verilerini kullanarak
        pdf_report.py ile birebir uyumlu canlı A4 HTML önizleme üretir.
        """
        color_hex_map = {
            "Lacivert": "#1E3A8A",
            "Petrol Yeşili": "#0F766E",
            "Bordo": "#881337",
            "Antrasit": "#334155",
        }
        accent = color_hex_map.get(color_name, "#1E3A8A")
        primary = "#0F172A"
        muted = "#475569"
        body_color = "#1E293B"

        is_executive = style == "Yönetici"
        is_minimal = style == "Minimalist Teknik"
        use_banner = is_executive

        full_name = _tr_upper(str(template.get("full_name") or "").strip()) or "AD SOYAD"
        full_name_html = html.escape(full_name)
        title_html = _esc(template.get("title"))

        contact_parts = []
        for key in ("email", "phone", "location", "linkedin", "github"):
            val = str(template.get(key) or "").strip()
            if val:
                contact_parts.append(html.escape(val))
        contact_html = " &nbsp;|&nbsp; ".join(contact_parts)

        photo_html = ""
        if photo_bytes:
            mime = _detect_img_mime(photo_bytes)
            b64_str = base64.b64encode(photo_bytes).decode("ascii")
            frame_border = "#FFFFFF" if use_banner else "#CBD5E1"
            photo_html = (
                f'<img src="data:{mime};base64,{b64_str}" alt="CV Fotoğrafı" '
                f'style="width:78px; height:104px; object-fit:cover; flex-shrink:0; '
                f'border:2px solid {frame_border}; background:#FFFFFF; border-radius:2px;" />'
            )

        # --- ÜST BAŞLIK (1. Adım kartları ve pdf_report.py ile birebir uyumlu) ---
        if use_banner:
            text_align = "left" if photo_html else "center"
            title_div = (
                f'<div style="font-size:12.5px; margin-top:4px; opacity:0.95;">{title_html}</div>'
                if title_html
                else ""
            )
            contact_div = (
                f'<div style="font-size:10px; margin-top:6px; opacity:0.9; '
                f'line-height:1.4; word-break:break-word;">{contact_html}</div>'
                if contact_html
                else ""
            )
            header_html = (
                f'<div style="background:{accent}; color:#FFFFFF; padding:22px 32px; '
                f'display:flex; align-items:center; gap:18px;">'
                f'{photo_html}'
                f'<div style="flex:1; min-width:0; text-align:{text_align};">'
                f'<div style="font-size:21px; font-weight:800; letter-spacing:0.6px; '
                f'line-height:1.2;">{full_name_html}</div>'
                f'{title_div}{contact_div}'
                f'</div></div>'
            )
        else:
            text_align = "center" if (is_minimal and not photo_html) else "left"
            title_color = muted if is_minimal else accent
            title_weight = "500" if is_minimal else "700"
            header_border = f"1.5px solid {accent}" if is_minimal else f"2.2px solid {accent}"
            top_pad = "30px 32px 12px 32px" if is_minimal else "26px 32px 12px 32px"
            title_div = (
                f'<div style="font-size:12.5px; font-weight:{title_weight}; color:{title_color}; '
                f'margin-top:3px;">{title_html}</div>'
                if title_html
                else ""
            )
            contact_div = (
                f'<div style="font-size:10px; color:{muted}; margin-top:5px; '
                f'line-height:1.4; word-break:break-word;">{contact_html}</div>'
                if contact_html
                else ""
            )
            header_html = (
                f'<div style="padding:{top_pad};">'
                f'<div style="display:flex; align-items:center; gap:18px; '
                f'padding-bottom:13px; border-bottom:{header_border};">'
                f'{photo_html}'
                f'<div style="flex:1; min-width:0; text-align:{text_align};">'
                f'<div style="font-size:22px; font-weight:800; color:{primary}; '
                f'letter-spacing:0.5px; line-height:1.2;">{full_name_html}</div>'
                f'{title_div}{contact_div}'
                f'</div></div></div>'
            )

        def section_block(sec_title: str, inner_html: str) -> str:
            heading = html.escape(_tr_upper(sec_title))
            sec_gap = "17px" if is_minimal else "14px"
            if is_executive:
                head_html = (
                    f'<div style="border-left:4px solid {accent}; padding-left:8px; '
                    f'font-size:11.5px; font-weight:800; color:{primary}; '
                    f'letter-spacing:0.5px; line-height:1.2; margin-bottom:4px;">{heading}</div>'
                    f'<div style="border-bottom:1px solid #CBD5E1; margin-bottom:8px;"></div>'
                )
            elif is_minimal:
                head_html = (
                    f'<div style="font-size:10.8px; font-weight:700; color:{accent}; '
                    f'letter-spacing:0.8px; padding-bottom:3px; margin-bottom:8px; '
                    f'border-bottom:1px solid #94A3B8;">{heading}</div>'
                )
            else:
                head_html = (
                    f'<div style="font-size:11.5px; font-weight:800; color:{accent}; '
                    f'letter-spacing:0.6px; padding-bottom:3px; margin-bottom:7px; '
                    f'border-bottom:1px solid #CBD5E1;">{heading}</div>'
                )
            return f'<div style="margin-bottom:{sec_gap};">{head_html}{inner_html}</div>'

        sections_html = []

        # 1. ÖZET
        summary = str(template.get("summary") or "").strip()
        if summary:
            summary_escaped = html.escape(summary).replace("\n", "<br/>")
            sections_html.append(
                section_block(
                    "Özet",
                    f'<div style="font-size:10.5px; color:{body_color}; '
                    f'line-height:1.5;">{summary_escaped}</div>',
                )
            )

        # 2. DENEYİM
        experiences = [
            e
            for e in (template.get("experience") or [])
            if isinstance(e, dict)
            and (str(e.get("role") or "").strip() or str(e.get("company") or "").strip())
        ]
        if experiences:
            exp_items = []
            for exp in experiences:
                role = _esc(exp.get("role"))
                company = _esc(exp.get("company"))
                dates = _esc(exp.get("dates"))
                header_left = (
                    f"{role} - {company}" if (role and company) else (role or company)
                )
                dates_html = (
                    f'<span style="font-size:9.8px; font-style:italic; '
                    f'color:{muted}; flex-shrink:0; max-width:36%; text-align:right; '
                    f'word-break:break-word;">{dates}</span>'
                    if dates
                    else ""
                )

                bullets_html = ""
                raw_bullets = [
                    b.strip().lstrip("-*• ").strip()
                    for b in str(exp.get("bullets") or "").splitlines()
                    if b.strip().lstrip("-*• ").strip()
                ]
                if raw_bullets:
                    li_str = "".join(
                        f'<li style="margin-bottom:2.8px;">{html.escape(b)}</li>'
                        for b in raw_bullets
                    )
                    bullets_html = (
                        f'<ul style="margin:3.5px 0 0 0; padding-left:17px; '
                        f'list-style-type:disc; font-size:10.2px; '
                        f'color:{body_color}; line-height:1.45;">{li_str}</ul>'
                    )

                exp_items.append(
                    f'<div style="margin-bottom:10px;">'
                    f'<div style="display:flex; justify-content:space-between; '
                    f'align-items:flex-start; gap:14px;">'
                    f'<span style="font-size:11px; font-weight:700; color:{primary}; '
                    f'flex:1; min-width:0; word-break:break-word;">{header_left}</span>'
                    f'{dates_html}</div>{bullets_html}</div>'
                )
            sections_html.append(section_block("Deneyim", "".join(exp_items)))

        # 3. EĞİTİM
        educations = [
            ed
            for ed in (template.get("education") or [])
            if isinstance(ed, dict)
            and (str(ed.get("school") or "").strip() or str(ed.get("degree") or "").strip())
        ]
        if educations:
            edu_items = []
            for ed in educations:
                school = _esc(ed.get("school"))
                degree = _esc(ed.get("degree"))
                dates = _esc(ed.get("dates"))
                details = _esc(ed.get("details"))
                left_text = school if school else degree

                dates_html = (
                    f'<span style="font-size:9.8px; font-style:italic; '
                    f'color:{muted}; flex-shrink:0; max-width:36%; text-align:right; '
                    f'word-break:break-word;">{dates}</span>'
                    if dates
                    else ""
                )
                degree_html = (
                    f'<div style="font-size:10.2px; color:{body_color}; '
                    f'margin-top:1.5px;">{degree}</div>'
                    if (degree and school)
                    else ""
                )
                details_html = (
                    f'<div style="font-size:9.8px; font-style:italic; '
                    f'color:{muted}; margin-top:1.5px;">{details}</div>'
                    if details
                    else ""
                )

                edu_items.append(
                    f'<div style="margin-bottom:9px;">'
                    f'<div style="display:flex; justify-content:space-between; '
                    f'align-items:flex-start; gap:14px;">'
                    f'<span style="font-size:10.8px; font-weight:700; color:{primary}; '
                    f'flex:1; min-width:0; word-break:break-word;">{left_text}</span>'
                    f'{dates_html}</div>{degree_html}{details_html}</div>'
                )
            sections_html.append(section_block("Eğitim", "".join(edu_items)))

        # 4. PROJELER
        projects = [
            p
            for p in (template.get("projects") or [])
            if isinstance(p, dict) and str(p.get("name") or "").strip()
        ]
        if projects:
            proj_items = []
            for proj in projects:
                name = _esc(proj.get("name"))
                tech = _esc(proj.get("tech"))
                desc = _esc(proj.get("description"))
                proj_title = f"{name} ({tech})" if tech else name
                desc_html = (
                    f'<ul style="margin:3px 0 0 0; padding-left:17px; '
                    f'list-style-type:disc; font-size:10.2px; '
                    f'color:{body_color}; line-height:1.45;"><li>{desc}</li></ul>'
                    if desc
                    else ""
                )
                proj_items.append(
                    f'<div style="margin-bottom:9px;">'
                    f'<div style="font-size:10.8px; font-weight:700; '
                    f'color:{primary}; word-break:break-word;">{proj_title}</div>'
                    f'{desc_html}</div>'
                )
            sections_html.append(section_block("Projeler", "".join(proj_items)))

        # 5. YETKİNLİKLER (Kutucuk / Etiket)
        raw_skills = [
            s.strip().lstrip("-*• ").strip()
            for s in re.split(r"[,;\n|•]+", str(template.get("skills") or ""))
            if s.strip().lstrip("-*• ").strip()
        ]
        if raw_skills:
            if is_minimal:
                p_bg, p_border, p_color = "#F1F5F9", "#CBD5E1", "#1E293B"
            else:
                p_bg = _blend_hex_with_white(accent, 0.09)
                p_border = _blend_hex_with_white(accent, 0.28)
                p_color = accent
            chips = "".join(
                f'<span style="display:inline-block; background:{p_bg}; '
                f'border:1px solid {p_border}; color:{p_color}; '
                f'font-size:9.8px; font-weight:700; padding:3.5px 9px; '
                f'border-radius:5px; line-height:1.25;">{html.escape(sk)}</span>'
                for sk in raw_skills
            )
            sections_html.append(
                section_block(
                    "Yetkinlikler",
                    f'<div style="display:flex; flex-wrap:wrap; gap:6px; margin-top:2px;">{chips}</div>',
                )
            )

        # 6. SERTİFİKALAR
        raw_certs = [
            c.strip().lstrip("-*• ").strip()
            for c in str(template.get("certificates") or "").splitlines()
            if c.strip().lstrip("-*• ").strip()
        ]
        if raw_certs:
            cert_li = "".join(
                f'<li style="margin-bottom:2.8px;">{html.escape(c)}</li>'
                for c in raw_certs
            )
            sections_html.append(
                section_block(
                    "Sertifikalar ve Eğitimler",
                    f'<ul style="margin:2px 0 0 0; padding-left:17px; '
                    f'list-style-type:disc; font-size:10.2px; '
                    f'color:{body_color}; line-height:1.45;">{cert_li}</ul>',
                )
            )

        if not sections_html:
            body_content = (
                '<div style="text-align:center; color:#94A3B8; font-size:11px; '
                'padding:60px 20px; border:1px dashed #CBD5E1; border-radius:8px;">'
                'Henüz içerik girilmedi. Önceki adımlardan bilgilerinizi doldurdukça '
                'A4 önizlemeniz burada canlı olarak görünecek.</div>'
            )
        else:
            body_content = "".join(sections_html)

        body_pad = "18px 32px 28px 32px" if use_banner else "14px 32px 28px 32px"

        return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 10px 8px 18px 8px;
    background: transparent;
    font-family: 'Liberation Sans', Arial, 'Segoe UI', Helvetica, sans-serif;
  }}
  .a4-sheet {{
    width: 100%;
    max-width: 680px;
    min-height: 780px;
    margin: 0 auto;
    background: #FFFFFF;
    color: {body_color};
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
    border-radius: 3px;
    overflow: hidden;
  }}
  .a4-body {{
    padding: {body_pad};
  }}
</style>
</head>
<body>
  <div class="a4-sheet">
    {header_html}
    <div class="a4-body">
      {body_content}
    </div>
  </div>
</body>
</html>"""

    def _init_template_state():
        if "cv_template" not in st.session_state:
            st.session_state["cv_template"] = {
                "full_name": "",
                "title": "",
                "email": "",
                "phone": "",
                "location": "",
                "linkedin": "",
                "github": "",
                "summary": "",
                "skills": "",
                "experience": [{"role": "", "company": "", "dates": "", "bullets": ""}],
                "education": [{"degree": "", "school": "", "dates": "", "details": ""}],
                "projects": [{"name": "", "tech": "", "description": ""}],
                "certificates": "",
            }
        if "builder_step" not in st.session_state:
            st.session_state["builder_step"] = 1
        if "builder_style" not in st.session_state:
            st.session_state["builder_style"] = "Modern Klasik"
        if "builder_color" not in st.session_state:
            st.session_state["builder_color"] = "Lacivert"
        if "photo_uploader_ver" not in st.session_state:
            st.session_state["photo_uploader_ver"] = 0
        if "cv_photo_focus_y" not in st.session_state:
            st.session_state["cv_photo_focus_y"] = 0.25

    st.markdown(
        """
    <style>
        .block-container {
            padding-top: 5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
            padding: 2rem 2.3rem;
            border-radius: 16px;
            color: #FFFFFF;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.25);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.15);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #E0F2FE;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 5px 12px;
            border-radius: 999px;
            letter-spacing: 0.4px;
            margin-bottom: 0.8rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 0.5rem 0;
            line-height: 1.2;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 1rem;
            color: #E2E8F0;
            margin: 0 0 1.1rem 0;
            max-width: 760px;
            line-height: 1.5;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }
        .hero-pill {
            background: rgba(15, 23, 42, 0.4);
            border: 1px solid rgba(255, 255, 255, 0.18);
            padding: 8px 14px;
            border-radius: 8px;
            font-size: 0.88rem;
            font-weight: 500;
            color: #F8FAFC;
        }
        div[data-testid="stMetric"] {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.25);
            padding: 16px 20px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
        }
        div[data-testid="stMetricLabel"] {
            color: var(--text-color);
            opacity: 0.85;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: var(--text-color);
            font-weight: 800;
        }
        button[data-baseweb="tab"] {
            font-weight: 600;
        }
        div.stButton > button[kind="primary"] {
            border-radius: 10px;
            padding: 0.6rem 1.2rem;
            font-weight: 600;
            transition: all 0.2s ease;
        }
    </style>
    """,
        unsafe_allow_html=True,
    )

    # --- ANA SAYFA MOD SEÇİCİ ---
    if "app_mode" not in st.session_state:
        st.session_state["app_mode"] = "analyzer"

    nav1, nav2 = st.columns(2)
    if nav1.button(
        t(
            "🎯 ATS CV Analiz & İK Değerlendirme",
            "🎯 ATS Resume Analyzer & HR Review",
        ),
        type="primary" if st.session_state["app_mode"] == "analyzer" else "secondary",
        use_container_width=True,
    ):
        st.session_state["app_mode"] = "analyzer"
        st.rerun()
    if nav2.button(
        t(
            "✨ Profesyonel CV Oluşturucu (Adım Adım Sihirbaz)",
            "✨ Professional Resume Builder (Step-by-Step)",
        ),
        type="primary" if st.session_state["app_mode"] == "builder" else "secondary",
        use_container_width=True,
    ):
        st.session_state["app_mode"] = "builder"
        st.rerun()

    st.write("")

    # ==============================================================================
    # MOD 1: TAM SAYFA PROFESYONEL CV OLUŞTURUCU (ADIM ADIM SİHİRBAZ)
    # ==============================================================================
    if st.session_state["app_mode"] == "builder":
        _init_template_state()
        tpl = st.session_state["cv_template"]
        step = st.session_state["builder_step"]
        style = st.session_state["builder_style"]
        color_name = st.session_state["builder_color"]

        color_hex_map = {
            "Lacivert": "#1E3A8A",
            "Petrol Yeşili": "#0F766E",
            "Bordo": "#881337",
            "Antrasit": "#334155",
        }
        accent_hex = color_hex_map.get(color_name, "#1E3A8A")
        pill_bg_hex = _blend_hex_with_white(accent_hex, 0.09)
        pill_border_hex = _blend_hex_with_white(accent_hex, 0.28)

        steps_info = [
            (1, t("1. Şablon", "1. Template")),
            (2, t("2. Kişisel", "2. Personal")),
            (3, t("3. Deneyim", "3. Experience")),
            (4, t("4. Eğitim", "4. Education")),
            (5, t("5. Projeler & Yetkinlik", "5. Projects & Skills")),
            (6, t("6. İndir", "6. Download")),
        ]

        st.markdown(
            f"""
            <div class="hero-banner" style="padding:1.4rem 2rem; margin-bottom:1.2rem;">
                <div class="hero-badge">{t("✨ Tam Ekran ATS CV Sihirbazı", "✨ Full-Screen ATS Resume Wizard")}</div>
                <h1 class="hero-title" style="font-size:1.7rem;">{t("CVRota - Ücretsiz Adım Adım Profesyonel CV Oluşturucu", "Step-by-Step Professional Resume Builder")}</h1>
                <p class="hero-subtitle" style="margin-bottom:0;">
                    {t("Bilgilerinizi adım adım girin veya mevcut CV'nizi tek tıkla içeri aktarın. Son adımda seçtiğiniz şablon ve renkle doğrudan PDF olarak indirebilirsiniz.", "Enter your details step by step or import your existing resume in one click. Download directly as a PDF in your chosen template and color.")}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        s_cols = st.columns(len(steps_info))
        for i, (s_num, s_label) in enumerate(steps_info):
            if s_cols[i].button(
                s_label,
                type="primary" if step == s_num else "secondary",
                use_container_width=True,
                key=f"step_btn_{s_num}",
            ):
                st.session_state["builder_step"] = s_num
                st.rerun()

        st.progress(step / len(steps_info))
        st.divider()

        _, center_col, _ = st.columns([0.08, 0.84, 0.08])
        with center_col:
            if step == 1:
                st.subheader(
                    t(
                        "1. Adım: Şablon & Renk Seçin",
                        "Step 1: Choose Template & Color",
                    )
                )
                st.write(
                    t(
                        "İsterseniz aşağıdan mevcut analiz ettiğiniz CV'yi tek tıkla tüm adımlara otomatik aktarabilir veya sıfırdan başlayabilirsiniz.",
                        "You can auto-fill all steps from your analyzed resume in one click or start from scratch.",
                    )
                )

                # --- CANLI RENK PALETİ SEÇİCİ ---
                new_color = st.radio(
                    t("🎨 Ana Renk Paleti", "🎨 Accent Color Palette"),
                    options=["Lacivert", "Petrol Yeşili", "Bordo", "Antrasit"],
                    format_func=lambda x: {
                        "Lacivert": t("🔵 Lacivert", "🔵 Navy"),
                        "Petrol Yeşili": t("🟢 Petrol Yeşili", "🟢 Teal"),
                        "Bordo": t("🔴 Bordo", "🔴 Burgundy"),
                        "Antrasit": t("⚫ Antrasit", "⚫ Slate"),
                    }[x],
                    index=["Lacivert", "Petrol Yeşili", "Bordo", "Antrasit"].index(
                        color_name
                    ),
                    horizontal=True,
                )
                if new_color != color_name:
                    st.session_state["builder_color"] = new_color
                    st.rerun()

                st.markdown(
                    f"#### {t('CV Şablon Tasarımını Seçin', 'Choose a Resume Template')}"
                )

                t_col1, t_col2, t_col3 = st.columns(3, gap="medium")

                templates_meta = [
                    {
                        "col": t_col1,
                        "name": "Modern Klasik",
                        "display": t("Modern Klasik", "Modern Classic"),
                        "desc": t(
                            "Beyaz sade üst başlık, renkli çizgi ve etiketli yetkinlikler.",
                            "Clean white header, accent divider & pill skills.",
                        ),
                        "preview_html": f"""
                        <div style="background:#FFFFFF; border-radius:8px; padding:12px; height:210px; color:#1E293B; font-family:sans-serif; box-shadow:0 4px 12px rgba(0,0,0,0.12); overflow:hidden;">
                            <div style="border-bottom:2px solid {accent_hex}; padding-bottom:6px; margin-bottom:8px;">
                                <div style="font-size:11px; font-weight:800; color:#0F172A; letter-spacing:0.5px;">AD SOYAD</div>
                                <div style="font-size:7px; color:{accent_hex}; font-weight:700;">Yönetim Bilişim Sistemleri</div>
                                <div style="font-size:5.5px; color:#64748B; margin-top:2px;">mail@ornek.com | 05xx | İstanbul</div>
                            </div>
                            <div style="font-size:6px; font-weight:800; color:{accent_hex}; border-bottom:0.5px solid #CBD5E1; padding-bottom:1px; margin-bottom:3px;">ÖZET</div>
                            <div style="height:3.5px; background:#CBD5E1; width:95%; border-radius:2px; margin-bottom:2.5px;"></div>
                            <div style="height:3.5px; background:#CBD5E1; width:82%; border-radius:2px; margin-bottom:7px;"></div>
                            <div style="font-size:6px; font-weight:800; color:{accent_hex}; border-bottom:0.5px solid #CBD5E1; padding-bottom:1px; margin-bottom:3px;">DENEYİM</div>
                            <div style="display:flex; justify-content:space-between; margin-bottom:2.5px;">
                                <div style="height:4px; background:#334155; width:48%; border-radius:2px;"></div>
                                <div style="height:3.5px; background:#94A3B8; width:22%; border-radius:2px;"></div>
                            </div>
                            <div style="font-size:5.5px; color:#475569; margin-bottom:2px;">• <span style="display:inline-block; height:3px; background:#E2E8F0; width:82%; border-radius:2px;"></span></div>
                            <div style="font-size:5.5px; color:#475569; margin-bottom:7px;">• <span style="display:inline-block; height:3px; background:#E2E8F0; width:72%; border-radius:2px;"></span></div>
                            <div style="font-size:6px; font-weight:800; color:{accent_hex}; border-bottom:0.5px solid #CBD5E1; padding-bottom:1px; margin-bottom:3px;">EĞİTİM</div>
                            <div style="height:4px; background:#334155; width:60%; border-radius:2px; margin-bottom:2.5px;"></div>
                            <div style="height:3px; background:#CBD5E1; width:40%; border-radius:2px; margin-bottom:7px;"></div>
                            <div style="font-size:6px; font-weight:800; color:{accent_hex}; border-bottom:0.5px solid #CBD5E1; padding-bottom:1px; margin-bottom:4px;">YETKİNLİKLER</div>
                            <div style="display:flex; gap:3px; flex-wrap:wrap;">
                                <span style="background:{pill_bg_hex}; border:0.6px solid {pill_border_hex}; color:{accent_hex}; font-size:5px; font-weight:700; padding:1.5px 5px; border-radius:3px;">Python</span>
                                <span style="background:{pill_bg_hex}; border:0.6px solid {pill_border_hex}; color:{accent_hex}; font-size:5px; font-weight:700; padding:1.5px 5px; border-radius:3px;">SQL</span>
                                <span style="background:{pill_bg_hex}; border:0.6px solid {pill_border_hex}; color:{accent_hex}; font-size:5px; font-weight:700; padding:1.5px 5px; border-radius:3px;">Excel</span>
                            </div>
                        </div>
                        """,
                    },
                    {
                        "col": t_col2,
                        "name": "Minimalist Teknik",
                        "display": t("Minimalist Teknik", "Minimalist Tech"),
                        "desc": t(
                            "Yazılım, veri ve mühendislik rolleri için sade çizgi.",
                            "Clean, airy layout for software, data & engineering.",
                        ),
                        "preview_html": f"""
                        <div style="background:#FFFFFF; border-radius:8px; padding:12px; height:210px; color:#111827; font-family:sans-serif; box-shadow:0 4px 12px rgba(0,0,0,0.12); overflow:hidden;">
                            <div style="text-align:center; border-bottom:1.5px solid {accent_hex}; padding-bottom:6px; margin-bottom:9px;">
                                <div style="font-size:11px; font-weight:800; letter-spacing:0.8px;">AD SOYAD</div>
                                <div style="font-size:5.5px; color:#64748B; margin-top:2px;">github.com/user | linkedin.com/in/user</div>
                            </div>
                            <div style="font-size:5.8px; font-weight:700; color:{accent_hex}; letter-spacing:0.5px; border-bottom:0.5px solid #94A3B8; padding-bottom:1px; margin-bottom:4px;">DENEYİM</div>
                            <div style="display:flex; justify-content:space-between; margin-bottom:2.5px;">
                                <div style="height:4px; background:#374151; width:50%; border-radius:1px;"></div>
                                <div style="height:3.5px; background:#94A3B8; width:20%; border-radius:1px;"></div>
                            </div>
                            <div style="font-size:5.5px; color:#64748B; margin-bottom:2px;">• <span style="display:inline-block; height:3px; background:#E2E8F0; width:84%; border-radius:1px;"></span></div>
                            <div style="font-size:5.5px; color:#64748B; margin-bottom:8px;">• <span style="display:inline-block; height:3px; background:#E2E8F0; width:74%; border-radius:1px;"></span></div>
                            <div style="font-size:5.8px; font-weight:700; color:{accent_hex}; letter-spacing:0.5px; border-bottom:0.5px solid #94A3B8; padding-bottom:1px; margin-bottom:4px;">PROJELER</div>
                            <div style="height:4px; background:#1F2937; width:45%; border-radius:1px; margin-bottom:2.5px;"></div>
                            <div style="font-size:5.5px; color:#64748B; margin-bottom:8px;">• <span style="display:inline-block; height:3px; background:#E2E8F0; width:80%; border-radius:1px;"></span></div>
                            <div style="font-size:5.8px; font-weight:700; color:{accent_hex}; letter-spacing:0.5px; border-bottom:0.5px solid #94A3B8; padding-bottom:1px; margin-bottom:4px;">YETKİNLİKLER</div>
                            <div style="display:flex; gap:3px; flex-wrap:wrap;">
                                <span style="background:#F1F5F9; border:0.6px solid #CBD5E1; color:#1E293B; font-size:5px; font-weight:700; padding:1.5px 5px; border-radius:3px;">Python</span>
                                <span style="background:#F1F5F9; border:0.6px solid #CBD5E1; color:#1E293B; font-size:5px; font-weight:700; padding:1.5px 5px; border-radius:3px;">SQL</span>
                                <span style="background:#F1F5F9; border:0.6px solid #CBD5E1; color:#1E293B; font-size:5px; font-weight:700; padding:1.5px 5px; border-radius:3px;">Git</span>
                            </div>
                        </div>
                        """,
                    },
                    {
                        "col": t_col3,
                        "name": "Yönetici",
                        "display": t("Yönetici", "Executive"),
                        "desc": t(
                            "Renkli başlık şeridi ve sol çizgili güçlü görünüm.",
                            "Bold colored banner & left-accent section headings.",
                        ),
                        "preview_html": f"""
                        <div style="background:#FFFFFF; border-radius:8px; height:210px; color:#1E293B; font-family:sans-serif; box-shadow:0 4px 12px rgba(0,0,0,0.12); overflow:hidden;">
                            <div style="background:{accent_hex}; color:#FFFFFF; padding:10px 12px; margin-bottom:9px; text-align:center;">
                                <div style="font-size:11px; font-weight:800; letter-spacing:0.6px;">AD SOYAD</div>
                                <div style="font-size:6.5px; color:#E2E8F0; margin-top:1px;">PROJE YÖNETİCİSİ / ANALİST</div>
                            </div>
                            <div style="padding:0 12px;">
                                <div style="font-size:6px; font-weight:800; color:#0F172A; border-left:2.5px solid {accent_hex}; padding-left:4px; margin-bottom:2px;">ÖZET</div>
                                <div style="border-bottom:0.5px solid #CBD5E1; margin-bottom:4px;"></div>
                                <div style="height:3.5px; background:#CBD5E1; width:96%; border-radius:2px; margin-bottom:2.5px;"></div>
                                <div style="height:3.5px; background:#CBD5E1; width:84%; border-radius:2px; margin-bottom:8px;"></div>
                                <div style="font-size:6px; font-weight:800; color:#0F172A; border-left:2.5px solid {accent_hex}; padding-left:4px; margin-bottom:2px;">DENEYİM</div>
                                <div style="border-bottom:0.5px solid #CBD5E1; margin-bottom:4px;"></div>
                                <div style="height:4px; background:#334155; width:62%; border-radius:2px; margin-bottom:2.5px;"></div>
                                <div style="font-size:5.5px; color:#475569; margin-bottom:2px;">• <span style="display:inline-block; height:3px; background:#E2E8F0; width:84%; border-radius:2px;"></span></div>
                                <div style="font-size:5.5px; color:#475569; margin-bottom:8px;">• <span style="display:inline-block; height:3px; background:#E2E8F0; width:72%; border-radius:2px;"></span></div>
                                <div style="font-size:6px; font-weight:800; color:#0F172A; border-left:2.5px solid {accent_hex}; padding-left:4px; margin-bottom:2px;">YETKİNLİKLER</div>
                                <div style="border-bottom:0.5px solid #CBD5E1; margin-bottom:4px;"></div>
                                <div style="display:flex; gap:3px; flex-wrap:wrap;">
                                    <span style="background:{pill_bg_hex}; border:0.6px solid {pill_border_hex}; color:{accent_hex}; font-size:5px; font-weight:700; padding:1.5px 5px; border-radius:3px;">Liderlik</span>
                                    <span style="background:{pill_bg_hex}; border:0.6px solid {pill_border_hex}; color:{accent_hex}; font-size:5px; font-weight:700; padding:1.5px 5px; border-radius:3px;">Analitik</span>
                                </div>
                            </div>
                        </div>
                        """,
                    },
                ]

                for tm in templates_meta:
                    is_selected = style == tm["name"]
                    border_color = accent_hex if is_selected else "rgba(148,163,184,0.3)"
                    with tm["col"]:
                        st.markdown(
                            f'<div style="border:2px solid {border_color}; border-radius:12px; padding:8px; background:rgba(15,23,42,0.08); margin-bottom:6px;">'
                            f'{tm["preview_html"]}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"**{tm['display']}**")
                        st.caption(tm["desc"])
                        if st.button(
                            t("✓ Seçili", "✓ Selected")
                            if is_selected
                            else t("Bu Şablonu Seç", "Select Template"),
                            key=f"tpl_select_{tm['name']}",
                            type="primary" if is_selected else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state["builder_style"] = tm["name"]
                            st.rerun()

                st.write("")
                if "last_cv_text" in st.session_state:
                    if st.button(
                        t(
                            "🤖 Analiz Edilen CV'mi Tüm Adımlara Otomatik Doldur",
                            "🤖 Auto-Fill All Steps from Analyzed Resume",
                        ),
                        type="primary",
                        use_container_width=True,
                    ):
                        last_analysis = st.session_state.get("last_analysis", {})
                        ai_res = last_analysis.get("ai_result")
                        with st.spinner(
                            t(
                                "CV bilgileriniz yapay zeka ile tüm adımlara ayrıştırılıyor...",
                                "Parsing your resume into all steps with AI...",
                            )
                        ):
                            ext_res = extract_cv_to_template_json(
                                cv_text=st.session_state["last_cv_text"],
                                job_desc=st.session_state.get("last_job_desc", ""),
                                seniority=st.session_state.get("last_seniority", "Genel"),
                                ai_data=ai_res["data"]
                                if (ai_res and ai_res.get("success"))
                                else None,
                                lang=LANG,
                            )
                            if ext_res["success"]:
                                st.session_state["cv_template"] = ext_res["template"]
                                st.success(
                                    t(
                                        "Tüm bilgiler şablona aktarıldı! Şimdi 'Devam Et' butonuna tıklayın.",
                                        "All details imported! Click 'Continue' to proceed.",
                                    )
                                )
                                st.rerun()
                            else:
                                st.error(ext_res["error"])
                else:
                    st.info(
                        t(
                            "İpucu: Önce **ATS CV Analiz** modunda bir CV yüklerseniz, tüm bilgileri buraya tek tıkla otomatik aktarabilirsiniz.",
                            "Tip: Upload a resume in **ATS Resume Analyzer** mode first to auto-fill all fields here in one click.",
                        )
                    )

            elif step == 2:
                st.subheader(
                    t(
                        "2. Adım: Kişisel Bilgiler & Profesyonel Özet",
                        "Step 2: Personal Info & Professional Summary",
                    )
                )

                # --- STANDART CV FOTOĞRAFI (OTOMATİK 3:4 VESİKALIK KIRPMA) ---
                p_col1, p_col2 = st.columns([1.2, 3])
                with p_col1:
                    if st.session_state.get("cv_photo_bytes"):
                        st.image(
                            st.session_state["cv_photo_bytes"],
                            width=120,
                            caption=t(
                                "Otomatik 3:4 Vesikalık", "Auto-Cropped 3:4 Portrait"
                            ),
                        )
                        if st.button(
                            t("🗑️ Fotoğrafı Kaldır", "🗑️ Remove Photo"),
                            key="remove_cv_photo",
                            use_container_width=True,
                        ):
                            st.session_state.pop("cv_photo_bytes", None)
                            st.session_state.pop("cv_photo_raw_bytes", None)
                            st.session_state["cv_photo_focus_y"] = 0.25
                            st.session_state["photo_uploader_ver"] = (
                                st.session_state.get("photo_uploader_ver", 0) + 1
                            )
                            st.rerun()
                    else:
                        st.info(
                            t(
                                "Otomatik 3:4 Kırpma\n(JPG / PNG)\nYüklediğiniz görsel\nvesikalık orana uyarlanır.",
                                "Auto 3:4 Crop\n(JPG / PNG)\nAny photo is framed\nas a crisp portrait.",
                            )
                        )

                with p_col2:
                    uploader_ver = st.session_state.get("photo_uploader_ver", 0)
                    uploaded_photo = st.file_uploader(
                        t(
                            "📸 Vesikalık Fotoğraf Ekle (İsteğe Bağlı)",
                            "📸 Upload Profile Photo (Optional)",
                        ),
                        type=["png", "jpg", "jpeg"],
                        key=f"cv_photo_uploader_{uploader_ver}",
                        help=t(
                            "Kare veya yatay fotoğraf yükleseniz bile esnemeden otomatik 3:4 vesikalık oranında kırpılır.",
                            "Even square or landscape photos are automatically cropped to a 3:4 portrait without stretching.",
                        ),
                    )
                    if uploaded_photo is not None:
                        raw_bytes = uploaded_photo.getvalue()
                        if raw_bytes != st.session_state.get("cv_photo_raw_bytes"):
                            st.session_state["cv_photo_raw_bytes"] = raw_bytes
                            st.session_state["cv_photo_bytes"] = prepare_cv_photo_bytes(
                                raw_bytes,
                                focus_y=st.session_state.get("cv_photo_focus_y", 0.25),
                            )
                            st.rerun()

                    if st.session_state.get("cv_photo_raw_bytes"):
                        new_focus_y = st.slider(
                            t(
                                "🎯 Dikey Kadraj Ayarı (0 = Üst / Baş, 1 = Alt)",
                                "🎯 Vertical Framing (0 = Top / Head, 1 = Bottom)",
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            value=float(st.session_state.get("cv_photo_focus_y", 0.25)),
                            step=0.05,
                            key="cv_photo_focus_slider",
                        )
                        if (
                            abs(
                                new_focus_y
                                - st.session_state.get("cv_photo_focus_y", 0.25)
                            )
                            > 1e-6
                        ):
                            st.session_state["cv_photo_focus_y"] = new_focus_y
                            st.session_state["cv_photo_bytes"] = prepare_cv_photo_bytes(
                                st.session_state["cv_photo_raw_bytes"],
                                focus_y=new_focus_y,
                            )
                            st.rerun()

                tpl["full_name"] = st.text_input(
                    t("Ad Soyad *", "Full Name *"), value=tpl.get("full_name", "")
                )
                tpl["title"] = st.text_input(
                    t("Hedef Unvan / Pozisyon", "Target Title / Role"),
                    value=tpl.get("title", ""),
                    placeholder=t(
                        "Örn: Yönetim Bilişim Sistemleri Öğrencisi / Veri Analisti",
                        "e.g. MIS Student / Data Analyst",
                    ),
                )
                c1, c2 = st.columns(2)
                tpl["email"] = c1.text_input(
                    t("E-posta *", "Email *"), value=tpl.get("email", "")
                )
                tpl["phone"] = c2.text_input(
                    t("Telefon *", "Phone *"), value=tpl.get("phone", "")
                )
                tpl["location"] = st.text_input(
                    t("Şehir / Ülke", "City / Country"),
                    value=tpl.get("location", ""),
                    placeholder=t("Örn: İstanbul, Türkiye", "e.g. Istanbul, Turkey"),
                )
                l1, l2 = st.columns(2)
                tpl["linkedin"] = l1.text_input(
                    "LinkedIn",
                    value=tpl.get("linkedin", ""),
                    placeholder="linkedin.com/in/...",
                )
                tpl["github"] = l2.text_input(
                    "GitHub",
                    value=tpl.get("github", ""),
                    placeholder="github.com/...",
                )
                tpl["summary"] = st.text_area(
                    t("Profesyonel Özet (2-3 cümle)", "Professional Summary (2-3 sentences)"),
                    value=tpl.get("summary", ""),
                    height=120,
                    placeholder=t(
                        "Kendinizi, güçlü yönlerinizi ve kariyer hedefinizi kısaca özetleyin...",
                        "Briefly summarize your background, strengths, and career goal...",
                    ),
                )

            elif step == 3:
                st.subheader(
                    t(
                        "3. Adım: İş & Staj Deneyimleri",
                        "Step 3: Work & Internship Experience",
                    )
                )
                for idx, exp in enumerate(tpl.get("experience", [])):
                    with st.container(border=True):
                        h1, h2 = st.columns([4, 1])
                        h1.markdown(f"**{t('Deneyim', 'Experience')} {idx + 1}**")
                        if len(tpl["experience"]) > 1 and h2.button(
                            t("🗑️ Sil", "🗑️ Delete"), key=f"del_exp_{idx}"
                        ):
                            tpl["experience"].pop(idx)
                            st.rerun()
                        e1, e2 = st.columns(2)
                        exp["role"] = e1.text_input(
                            t("Pozisyon / Rol", "Role / Position"),
                            value=exp.get("role", ""),
                            key=f"exp_role_{idx}",
                        )
                        exp["company"] = e2.text_input(
                            t("Şirket / Kurum", "Company / Organization"),
                            value=exp.get("company", ""),
                            key=f"exp_comp_{idx}",
                        )
                        exp["dates"] = st.text_input(
                            t("Tarih Aralığı", "Dates"),
                            value=exp.get("dates", ""),
                            placeholder=t("Örn: Haz 2025 - Eyl 2025", "e.g. Jun 2025 - Sep 2025"),
                            key=f"exp_date_{idx}",
                        )
                        exp["bullets"] = st.text_area(
                            t(
                                "Başarılar & Görevler (Her satıra 1 madde yazın)",
                                "Achievements & Duties (1 bullet per line)",
                            ),
                            value=exp.get("bullets", ""),
                            height=105,
                            key=f"exp_bul_{idx}",
                        )
                if st.button(
                    t("➕ Yeni Deneyim Ekle", "➕ Add Experience"),
                    use_container_width=True,
                ):
                    tpl["experience"].append(
                        {"role": "", "company": "", "dates": "", "bullets": ""}
                    )
                    st.rerun()

            elif step == 4:
                st.subheader(t("4. Adım: Eğitim Bilgileri", "Step 4: Education"))
                for idx, ed in enumerate(tpl.get("education", [])):
                    with st.container(border=True):
                        h1, h2 = st.columns([4, 1])
                        h1.markdown(f"**{t('Eğitim', 'Education')} {idx + 1}**")
                        if len(tpl["education"]) > 1 and h2.button(
                            t("🗑️ Sil", "🗑️ Delete"), key=f"del_edu_{idx}"
                        ):
                            tpl["education"].pop(idx)
                            st.rerun()
                        ed["school"] = st.text_input(
                            t("Üniversite / Okul", "University / School"),
                            value=ed.get("school", ""),
                            key=f"edu_sch_{idx}",
                        )
                        ed1, ed2 = st.columns(2)
                        ed["degree"] = ed1.text_input(
                            t("Bölüm / Derece", "Major / Degree"),
                            value=ed.get("degree", ""),
                            key=f"edu_deg_{idx}",
                        )
                        ed["dates"] = ed2.text_input(
                            t("Tarih Aralığı", "Dates"),
                            value=ed.get("dates", ""),
                            placeholder="2024 - 2028",
                            key=f"edu_date_{idx}",
                        )
                        ed["details"] = st.text_input(
                            t(
                                "Ek Not / Ortalama (opsiyonel)",
                                "Extra Note / GPA (optional)",
                            ),
                            value=ed.get("details", ""),
                            key=f"edu_det_{idx}",
                        )
                if st.button(
                    t("➕ Yeni Eğitim Ekle", "➕ Add Education"),
                    use_container_width=True,
                ):
                    tpl["education"].append(
                        {"degree": "", "school": "", "dates": "", "details": ""}
                    )
                    st.rerun()

            elif step == 5:
                st.subheader(
                    t(
                        "5. Adım: Projeler, Yetkinlikler & Sertifikalar",
                        "Step 5: Projects, Skills & Certificates",
                    )
                )
                for idx, proj in enumerate(tpl.get("projects", [])):
                    with st.container(border=True):
                        h1, h2 = st.columns([4, 1])
                        h1.markdown(f"**{t('Proje', 'Project')} {idx + 1}**")
                        if len(tpl["projects"]) > 1 and h2.button(
                            t("🗑️ Sil", "🗑️ Delete"), key=f"del_proj_{idx}"
                        ):
                            tpl["projects"].pop(idx)
                            st.rerun()
                        p1, p2 = st.columns(2)
                        proj["name"] = p1.text_input(
                            t("Proje Adı", "Project Name"),
                            value=proj.get("name", ""),
                            key=f"proj_name_{idx}",
                        )
                        proj["tech"] = p2.text_input(
                            t("Kullanılan Teknolojiler", "Technologies Used"),
                            value=proj.get("tech", ""),
                            key=f"proj_tech_{idx}",
                        )
                        proj["description"] = st.text_area(
                            t("Kısa Açıklama", "Short Description"),
                            value=proj.get("description", ""),
                            height=80,
                            key=f"proj_desc_{idx}",
                        )
                if st.button(
                    t("➕ Yeni Proje Ekle", "➕ Add Project"),
                    use_container_width=True,
                ):
                    tpl["projects"].append({"name": "", "tech": "", "description": ""})
                    st.rerun()

                st.write("")
                tpl["skills"] = st.text_area(
                    t(
                        "🛠️ Yetkinlikler (virgülle ayırarak yazın)",
                        "🛠️ Skills (comma-separated)",
                    ),
                    value=tpl.get("skills", ""),
                    height=90,
                    placeholder="Python, SQL, Data Analysis, Streamlit, Git, English",
                )
                tpl["certificates"] = st.text_area(
                    t(
                        "📜 Sertifikalar & Eğitimler (her satıra 1 adet)",
                        "📜 Certificates & Courses (1 per line)",
                    ),
                    value=tpl.get("certificates", ""),
                    height=90,
                )

            elif step == 6:
                st.subheader(
                    t(
                        "6. Adım: Canlı A4 Önizleme & PDF İndirme",
                        "Step 6: Live A4 Preview & Download PDF",
                    )
                )
                st.caption(
                    t(
                        "Sol taraftan şablon ve rengi değiştirdiğinizde sağdaki A4 önizleme anında güncellenir. Beğendiğinizde tek tıkla PDF olarak indirebilirsiniz.",
                        "Change the template or color on the left to update the live A4 preview on the right, then download as PDF.",
                    )
                )

                ctrl_col, preview_col = st.columns([0.95, 1.55], gap="large")

                with ctrl_col:
                    with st.container(border=True):
                        st.markdown(f"**{t('🎨 Tasarım Ayarları', '🎨 Design Settings')}**")

                        style_options = ["Modern Klasik", "Minimalist Teknik", "Yönetici"]
                        new_style = st.selectbox(
                            t("Şablon Tasarımı", "Template Style"),
                            options=style_options,
                            index=(
                                style_options.index(style) if style in style_options else 0
                            ),
                        )
                        if new_style != style:
                            st.session_state["builder_style"] = new_style
                            style = new_style

                        color_options = ["Lacivert", "Petrol Yeşili", "Bordo", "Antrasit"]
                        new_color = st.selectbox(
                            t("Ana Renk Paleti", "Accent Color Palette"),
                            options=color_options,
                            index=(
                                color_options.index(color_name)
                                if color_name in color_options
                                else 0
                            ),
                        )
                        if new_color != color_name:
                            st.session_state["builder_color"] = new_color
                            color_name = new_color

                        photo_bytes = st.session_state.get("cv_photo_bytes")
                        if photo_bytes:
                            st.success(
                                t(
                                    "📸 3:4 vesikalık fotoğrafınız önizlemeye ve PDF'e eklendi.",
                                    "📸 Your 3:4 portrait photo is included in the preview and PDF.",
                                )
                            )
                        else:
                            st.info(
                                t(
                                    "Fotoğrafsız tasarım aktif. İsterseniz 2. Adımdan fotoğraf ekleyebilirsiniz.",
                                    "Photo-free layout active. You can add a photo in Step 2.",
                                )
                            )

                    st.write("")
                    templated_pdf_bytes = generate_templated_cv_pdf(
                        tpl,
                        style,
                        photo_bytes=st.session_state.get("cv_photo_bytes"),
                        accent_color=color_name,
                    )
                    st.download_button(
                        label=t(
                            f"📥 PDF İndir ({style} - {color_name})",
                            f"📥 Download PDF ({style} - {color_name})",
                        ),
                        data=templated_pdf_bytes,
                        file_name=f"ATS_CV_{style.replace(' ', '_')}_{color_name.replace(' ', '_')}.pdf",
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True,
                    )
                    if st.button(
                        t("← Bilgileri Düzenlemeye Dön", "← Back to Edit"),
                        use_container_width=True,
                    ):
                        st.session_state["builder_step"] = 2
                        st.rerun()

                    # Hızlı doluluk / tahmini sayfa uyarısı
                    all_text = " ".join([
                        str(tpl.get("summary") or ""),
                        str(tpl.get("skills") or ""),
                        str(tpl.get("certificates") or ""),
                        " ".join(
                            str(e.get("bullets") or "")
                            for e in (tpl.get("experience") or [])
                            if isinstance(e, dict)
                        ),
                        " ".join(
                            str(p.get("description") or "")
                            for p in (tpl.get("projects") or [])
                            if isinstance(p, dict)
                        ),
                    ])
                    word_est = len(all_text.split())
                    density_text = (
                        t("~1 sayfa (ideal)", "~1 page (ideal)")
                        if word_est <= 480
                        else t("2. sayfaya taşabilir", "may spill onto page 2")
                    )
                    st.caption(
                        t(
                            f"📄 Yaklaşık içerik: **{word_est} kelime** — {density_text}",
                            f"📄 Estimated content: **{word_est} words** — {density_text}",
                        )
                    )

                with preview_col:
                    st.markdown(
                        f"**{t('👁️ Canlı A4 Önizleme', '👁️ Live A4 Preview')}** "
                        f"— `{style}` · `{color_name}`"
                    )
                    preview_html = build_cv_a4_preview_html(
                        template=tpl,
                        style=style,
                        color_name=color_name,
                        photo_bytes=st.session_state.get("cv_photo_bytes"),
                    )
                    components.html(preview_html, height=840, scrolling=True)

            if step < 6:
                st.write("")
                st.divider()
                nav_back, nav_next = st.columns(2)
                if step > 1:
                    if nav_back.button(
                        t("← Geri", "← Back"), use_container_width=True
                    ):
                        st.session_state["builder_step"] -= 1
                        st.rerun()
                if nav_next.button(
                    t("Devam Et →", "Continue →"),
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state["builder_step"] += 1
                    st.rerun()

    # ==============================================================================
    # MOD 2: MEVCUT ATS CV ANALİZ & İK DEĞERLENDİRME SAYFASI
    # ==============================================================================
    else:
        st.markdown(
            f"""
            <div class="hero-banner">
                <div class="hero-badge">{t("⚡ Yapay Zeka Destekli HR Tech Aracı", "⚡ AI-Powered HR Tech Tool")}</div>
                <h1 class="hero-title">{t("CVRota - Ücretsiz ATS Kontrol &amp; Akıllı CV Analiz Sistemi", "Free ATS Checker &amp; Smart Resume Analyzer")}</h1>
                <p class="hero-subtitle">
                    {t(
                        "CV'nizi yükleyerek saniyeler içinde <strong>ücretsiz ATS kontrolü</strong> yapın. <strong>Kural tabanlı tarama</strong>, <strong>yapay zeka değerlendirmesi</strong> ve <strong>sesli/yazılı mülakat simülatörü</strong> ile iş başvurularına hazır olun.",
                        "Upload your resume to run a <strong>free ATS check</strong> in seconds. Get <strong>rule-based scoring</strong>, <strong>AI feedback</strong>, and a <strong>voice/text mock interview simulator</strong> to ace your next application.",
                    )}
                </p>
                <div class="hero-pills">
                    <span class="hero-pill">{t("✅ Kural Tabanlı Tarama", "✅ Rule-Based Scan")}</span>
                    <span class="hero-pill">{t("🤖 AI Cümle Güçlendirme", "🤖 AI Bullet Enhancement")}</span>
                    <span class="hero-pill">{t("🔒 Verileriniz Saklanmaz (KVKK Dostu)", "🔒 Privacy-First (No Data Stored)")}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        col_left, col_right = st.columns([1, 1.3], gap="large")

        with col_left:
            st.subheader(t("1. Bilgileri Girin", "1. Upload & Details"))
            uploaded_file = st.file_uploader(
                t(
                    "CV'nizi yükleyin (PDF, DOCX, PNG, JPG)",
                    "Upload your resume (PDF, DOCX, PNG, JPG)",
                ),
                type=["pdf", "docx", "png", "jpg", "jpeg"],
            )

            job_desc = st.text_area(
                t(
                    "Hedef İş İlanı (İsteğe Bağlı)",
                    "Target Job Description (Optional)",
                ),
                height=220,
                placeholder=t(
                    "Başvuracağınız iş ilanının gereksinimler kısmını buraya yapıştırırsanız anahtar kelime uyumu çok daha net hesaplanır...",
                    "Paste the job requirements here for accurate keyword matching...",
                ),
            )
            seniority = st.selectbox(
                t("🎯 Hedef Deneyim Seviyesi", "🎯 Target Experience Level"),
                options=[
                    "Stajyer / Yeni Mezun",
                    "Junior (0-2 yıl)",
                    "Mid-Level (2-5 yıl)",
                    "Senior (5+ yıl)",
                ],
                index=0,
                help=t(
                    "Yapay zeka değerlendirmesini bu seviyeye göre adil şekilde yapar.",
                    "AI calibrates its evaluation fairly based on this level.",
                ),
            )

            use_ai = st.checkbox(
                t(
                    "Yapay Zeka (Gemini) ile Detaylı Yorumla",
                    "Include Detailed AI Review (Gemini)",
                ),
                value=True,
            )
            analyze_btn = st.button(
                t("🚀 CV'yi Analiz Et", "🚀 Analyze Resume"),
                type="primary",
                use_container_width=True,
            )

        if analyze_btn:
            if uploaded_file is None:
                st.warning(
                    t(
                        "Lütfen önce bir PDF, DOCX veya görsel dosyası yükleyin.",
                        "Please upload a PDF, DOCX, or image file first.",
                    )
                )
            else:
                with st.spinner(
                    t(
                        "CV okunuyor ve ATS kuralları çalıştırılıyor...",
                        "Reading resume and running ATS checks...",
                    )
                ):
                    parsed = extract_text_from_cv(uploaded_file)

                if not parsed["success"]:
                    st.error(parsed["error"])
                    st.session_state.pop("last_analysis", None)
                elif parsed.get("word_count", 0) < 30:
                    st.warning(
                        t(
                            "Yüklenen dosyadan çok az metin okundu (30 kelimeden az). Lütfen okunaklı ve eksiksiz bir CV yüklediğinizden emin olun.",
                            "Very little text was extracted (under 30 words). Please upload a clear and complete resume.",
                        )
                    )
                    st.session_state.pop("last_analysis", None)
                else:
                    rule_result = run_rule_checks(
                        cv_text=parsed["text"],
                        page_count=parsed["page_count"],
                        job_desc=job_desc,
                    )
                    rule_score = rule_result["score"]

                    ai_result = None
                    if use_ai:
                        with st.spinner(
                            t(
                                "Yapay zeka CV'nizi kıdemli bir İK yöneticisi gibi inceliyor...",
                                "AI is reviewing your resume like a senior HR director...",
                            )
                        ):
                            ai_result = cached_analyze_cv_with_ai(
                                cv_text=parsed["text"],
                                job_desc=job_desc,
                                seniority=seniority,
                                lang=LANG,
                            )

                    if ai_result and ai_result["success"]:
                        ai_score = int(ai_result["data"].get("ai_score", rule_score))
                        final_score = int((rule_score * 0.70) + (ai_score * 0.30))
                        verdict = ai_result["data"].get(
                            "verdict", t("Riskli", "Risky")
                        )
                    else:
                        final_score = rule_score
                        if final_score >= 75:
                            verdict = t("Geçer", "Pass")
                        elif final_score >= 50:
                            verdict = t("Riskli", "Risky")
                        else:
                            verdict = t("Geçmez", "Fail")

                    if "last_analysis" in st.session_state:
                        st.session_state["prev_analysis_scores"] = {
                            "final_score": st.session_state["last_analysis"][
                                "final_score"
                            ],
                            "rule_score": st.session_state["last_analysis"][
                                "rule_score"
                            ],
                        }

                    st.session_state["last_analysis"] = {
                        "parsed": parsed,
                        "rule_result": rule_result,
                        "rule_score": rule_score,
                        "ai_result": ai_result,
                        "final_score": final_score,
                        "verdict": verdict,
                        "use_ai": use_ai,
                        "has_job_desc": bool(job_desc.strip()),
                    }
                    st.session_state["last_cv_text"] = parsed["text"]
                    st.session_state["last_job_desc"] = job_desc
                    st.session_state["last_seniority"] = seniority
                    st.session_state["hr_chat"] = []

        with col_right:
            st.subheader(t("2. Analiz Sonuçları", "2. Analysis Results"))

            if "last_analysis" not in st.session_state:
                st.info(
                    t(
                        "Sol taraftan CV'nizi yükleyip **CV'yi Analiz Et** butonuna tıklayın.",
                        "Upload your resume on the left and click **Analyze Resume**.",
                    )
                )
            else:
                res = st.session_state["last_analysis"]
                parsed = res["parsed"]
                rule_result = res["rule_result"]
                rule_score = res["rule_score"]
                ai_result = res["ai_result"]
                final_score = res["final_score"]
                verdict = res["verdict"]
                saved_use_ai = res["use_ai"]
                has_job_desc = res["has_job_desc"]

                if parsed.get("used_ocr"):
                    st.info(
                        t(
                            "🔍 Görsel / taranmış içerik tespit edildi ve **Gemini Vision OCR** ile metne dönüştürüldü.",
                            "🔍 Scanned/image content detected and converted via **Gemini Vision OCR**.",
                        )
                    )

                prev_scores = st.session_state.get("prev_analysis_scores")
                final_delta = None
                rule_delta = None
                if prev_scores:
                    diff_final = final_score - prev_scores["final_score"]
                    diff_rule = rule_score - prev_scores["rule_score"]
                    final_delta = f"{diff_final:+d} ({t('Önceki', 'Prev')}: {prev_scores['final_score']})"
                    rule_delta = f"{diff_rule:+d} ({t('Önceki', 'Prev')}: {prev_scores['rule_score']})"

                m1, m2, m3 = st.columns(3)
                m1.metric(
                    t("Genel ATS Skoru", "Overall ATS Score"),
                    f"{final_score} / 100",
                    delta=final_delta,
                )
                m2.metric(
                    t("Kural Skoru", "Rule Score"),
                    f"{rule_score} / 100",
                    delta=rule_delta,
                )
                m3.metric(t("Durum", "Status"), verdict)

                if final_score >= 75:
                    st.success(
                        t(
                            "Tebrikler! CV'nizin ATS filtrelerinden geçme ihtimali **yüksek**.",
                            "Great job! Your resume has a **high** chance of passing ATS filters.",
                        )
                    )
                elif final_score >= 50:
                    st.warning(
                        t(
                            "Dikkat! CV'niz **riskli** bölgede. Aşağıdaki eksikleri tamamlamak şansınızı ciddi artırır.",
                            "Heads up! Your resume is in the **risky** zone. Fixing the gaps below will boost your chances.",
                        )
                    )
                else:
                    st.error(
                        t(
                            "CV'niz mevcut haliyle ATS'de **elenme riski** taşıyor. Acil düzenleme önerilerine göz atın.",
                            "Your resume faces a **high rejection risk** in ATS. Review the priority action plan below.",
                        )
                    )

                st.progress(final_score / 100)

                st.markdown(
                    t(
                        "#### 📊 Kriter Bazlı ATS Dağılımı",
                        "#### 📊 ATS Score Breakdown",
                    )
                )
                effective_ai_score = (
                    int(ai_result["data"].get("ai_score", rule_score))
                    if (ai_result and ai_result["success"])
                    else rule_score
                )
                radar_fig = create_ats_radar_chart(
                    rule_result=rule_result,
                    ai_score=effective_ai_score,
                    has_job_desc=has_job_desc,
                )
                st.plotly_chart(radar_fig, use_container_width=True)

                b1, b2 = st.columns(2)
                pdf_bytes = generate_pdf_report(
                    final_score=final_score,
                    rule_score=rule_score,
                    verdict=verdict,
                    rule_result=rule_result,
                    ai_result=ai_result,
                )
                b1.download_button(
                    label=t(
                        "📥 Analiz Raporunu İndir (PDF)",
                        "📥 Download Report (PDF)",
                    ),
                    data=pdf_bytes,
                    file_name="ATS_Analiz_Raporu.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
                if b2.button(
                    t(
                        "✨ Bu CV'yi Sihirbazda Yeniden Oluştur →",
                        "✨ Rebuild This Resume in Wizard →",
                    ),
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state["app_mode"] = "builder"
                    st.session_state["builder_step"] = 1
                    st.rerun()

                tab1, tab2 = st.tabs([
                    t("✅ Kural Tabanlı Kontroller", "✅ Rule-Based Checks"),
                    t("🤖 Yapay Zeka Yorumu", "🤖 AI Evaluation"),
                ])

                with tab1:
                    st.markdown(t("#### İletişim Bilgileri", "#### Contact Info"))
                    c = rule_result["contact"]
                    st.write(f"{'✅' if c['email'] else '❌'} {t('E-posta adresi', 'Email address')}")
                    st.write(f"{'✅' if c['phone'] else '❌'} {t('Telefon numarası', 'Phone number')}")
                    st.write(f"{'✅' if c['linkedin'] else '❌'} {t('LinkedIn bağlantısı', 'LinkedIn profile')}")
                    st.write(f"{'✅' if c['github'] else '❌'} {t('GitHub bağlantısı', 'GitHub profile')}")

                    st.markdown(t("#### Biçim ve Uzunluk", "#### Format & Length"))
                    f = rule_result["format"]
                    st.write(
                        f"{'✅' if f['length_ok'] else '⚠️'} {t('Kelime sayısı', 'Word count')}:"
                        f" **{f['word_count']}** ({t('İdeal: 150–950', 'Ideal: 150–950')})"
                    )
                    st.write(
                        f"{'✅' if f['pages_ok'] else '⚠️'} {t('Sayfa sayısı', 'Page count')}:"
                        f" **{f['page_count']}** ({t('İdeal: 1–2', 'Ideal: 1–2')})"
                    )

                    st.markdown(t("#### Standart Bölüm Başlıkları", "#### Standard Sections"))
                    s = rule_result["sections"]
                    if s["found"]:
                        st.write(f"**{t('Bulunanlar', 'Found')}:** " + ", ".join(s["found"]))
                    if s["missing"]:
                        st.write(f"**{t('Eksik Olanlar', 'Missing')}:** " + ", ".join(s["missing"]))

                    if has_job_desc:
                        st.markdown(
                            t(
                                "#### 🏷️ İş İlanı Anahtar Kelime Eşleşmesi",
                                "#### 🏷️ Job Keyword Match",
                            )
                        )
                        k = rule_result["keywords"]
                        st.write(f"**{t('Eşleşme Oranı', 'Match Rate')}:** %{k['match_rate']}")
                        if k["matched"]:
                            st.markdown(f"**{t('Eşleşen Anahtar Kelimeler', 'Matched Keywords')}:**")
                            st.markdown(
                                render_keyword_badges(k["matched"], "matched"),
                                unsafe_allow_html=True,
                            )
                        if k["missing"]:
                            st.markdown(f"**{t('Eksik Görünebilen Anahtar Kelimeler', 'Missing Keywords')}:**")
                            st.markdown(
                                render_keyword_badges(k["missing"], "missing"),
                                unsafe_allow_html=True,
                            )

                    impact = rule_result.get("impact", {})
                    if impact:
                        st.markdown(
                            t(
                                "#### 📈 Etki, Aksiyon Fiilleri & İfade Kalitesi",
                                "#### 📈 Impact, Action Verbs & Phrase Quality",
                            )
                        )
                        ic1, ic2, ic3 = st.columns(3)
                        ic1.metric(
                            t("Sayısal Metrik", "Quantified Metrics"),
                            f"{impact.get('metric_count', 0)}",
                        )
                        ic2.metric(
                            t("Aksiyon Fiili", "Action Verbs"),
                            f"{impact.get('action_verb_count', 0)}",
                        )
                        ic3.metric(
                            t("Zayıf / Klişe İfade", "Weak / Cliché Phrases"),
                            f"{len(impact.get('weak_phrases', []))}",
                        )

                        if impact.get("action_verbs"):
                            st.markdown(
                                f"**{t('Tespit Edilen Güçlü Aksiyon Fiilleri', 'Detected Strong Action Verbs')}:**"
                            )
                            st.markdown(
                                render_keyword_badges(impact["action_verbs"], "matched"),
                                unsafe_allow_html=True,
                            )
                        else:
                            st.info(
                                t(
                                    "CV'nizde 'geliştirdim, tasarladım, analiz ettim, otomatize ettim' gibi güçlü aksiyon fiilleri kullanmak etkinizi artırır.",
                                    "Using strong action verbs like 'built, designed, analyzed, automated' strengthens your impact.",
                                )
                            )

                        if impact.get("weak_phrases"):
                            st.markdown(
                                f"**{t('Kaçınılması Önerilen Zayıf / Klişe İfadeler', 'Weak / Cliché Phrases to Avoid')}:**"
                            )
                            st.markdown(
                                render_keyword_badges(impact["weak_phrases"], "missing"),
                                unsafe_allow_html=True,
                            )
                        else:
                            st.success(
                                t(
                                    "Harika! CV'nizde pasif veya kanıtsız klişe ifade tespit edilmedi.",
                                    "Great! No passive or cliché phrases were detected in your resume.",
                                )
                            )

                with tab2:
                    if not saved_use_ai:
                        st.info(
                            t(
                                "Yapay zeka analizi seçeneği kapalı.",
                                "AI evaluation option is disabled.",
                            )
                        )
                    elif ai_result and not ai_result["success"]:
                        st.error(ai_result["error"])
                    elif ai_result and ai_result["success"]:
                        data = ai_result["data"]

                        first_imp = data.get("first_impression_6sec")
                        if first_imp:
                            st.info(
                                f"**{t('⏱️ İK’cının İlk 6 Saniye İzlenimi', '⏱️ 6-Second Recruiter Impression')}:**\n\n{first_imp}"
                            )

                        st.markdown(t("#### Genel Değerlendirme", "#### Overall Summary"))
                        st.write(data.get("summary", ""))

                        rewritten_sum = data.get("rewritten_summary")
                        if rewritten_sum:
                            st.markdown(
                                t(
                                    "#### ✍️ CV'nize Ekleyebileceğiniz Hazır Güçlü Özet",
                                    "#### ✍️ Ready-to-Use Stronger Summary",
                                )
                            )
                            st.caption(
                                t(
                                    "Sağ üstteki kopyalama simgesiyle doğrudan alıp CV'nizin en üstüne yapıştırabilirsiniz:",
                                    "Click the copy icon in the top right and paste it at the top of your resume:",
                                )
                            )
                            st.code(rewritten_sum, language=None)

                        strengths = data.get("strengths", [])
                        if isinstance(strengths, list) and strengths:
                            st.markdown(
                                t(
                                    "#### 🌟 Öne Çıkan Güçlü Yönleriniz",
                                    "#### 🌟 Key Strengths",
                                )
                            )
                            for s_item in strengths:
                                st.success(f"✓ {s_item}")

                        role_matches = data.get("role_matches", [])
                        if isinstance(role_matches, list) and role_matches:
                            st.markdown(
                                t(
                                    "#### 🎯 CV'nize En Uygun 3 Pozisyon",
                                    "#### 🎯 Top 3 Matching Roles",
                                )
                            )
                            r_cols = st.columns(min(3, len(role_matches)))
                            for idx, rm in enumerate(role_matches[:3]):
                                with r_cols[idx]:
                                    with st.container(border=True):
                                        st.markdown(f"**{rm.get('role', '')}**")
                                        pct = int(rm.get("match_percent", 0))
                                        st.progress(max(0, min(100, pct)) / 100)
                                        st.caption(
                                            f"**%{pct} {t('uyum', 'match')}** — {rm.get('reason', '')}"
                                        )

                        cat_scores = data.get("category_scores", {})
                        if isinstance(cat_scores, dict) and cat_scores:
                            st.markdown(
                                t(
                                    "#### 📊 Kategori Bazlı İK Puanlaması",
                                    "#### 📊 HR Category Scores",
                                )
                            )
                            labels = [
                                t("Rol / Teknik Uyum", "Role / Tech Fit"),
                                t("Ölçülebilir Etki", "Measurable Impact"),
                                t("ATS Okunabilirliği", "ATS Readability"),
                                t("Akış ve Tutarlılık", "Clarity & Flow"),
                            ]
                            values = [
                                cat_scores.get("role_fit", 0),
                                cat_scores.get("impact_metrics", 0),
                                cat_scores.get("ats_readability", 0),
                                cat_scores.get("clarity_structure", 0),
                            ]
                            hr_fig = go.Figure(
                                data=go.Scatterpolar(
                                    r=values + [values[0]],
                                    theta=labels + [labels[0]],
                                    fill="toself",
                                    fillcolor="rgba(255, 75, 75, 0.25)",
                                    line=dict(color="#FF4B4B", width=3),
                                )
                            )
                            hr_fig.update_layout(
                                polar=dict(
                                    bgcolor="rgba(0,0,0,0)",
                                    radialaxis=dict(
                                        visible=True,
                                        range=[0, 100],
                                        gridcolor="rgba(148, 163, 184, 0.3)",
                                    ),
                                    angularaxis=dict(
                                        gridcolor="rgba(148, 163, 184, 0.3)",
                                    ),
                                ),
                                showlegend=False,
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                height=320,
                                margin=dict(l=40, r=40, t=25, b=25),
                            )
                            st.plotly_chart(hr_fig, use_container_width=True)

                        red_flags = data.get("red_flags", [])
                        if isinstance(red_flags, list) and red_flags:
                            st.markdown(
                                t(
                                    "#### 🚩 Kırmızı Bayraklar & Dikkat Çeken Riskler",
                                    "#### 🚩 Red Flags & Risks",
                                )
                            )
                            for flag in red_flags:
                                st.warning(str(flag))

                        st.markdown(
                            t(
                                "#### Eksik Kritik Yetkinlikler",
                                "#### Missing Critical Skills",
                            )
                        )
                        for skill in data.get("missing_skills", []):
                            st.write(f"- {skill}")

                        kw_bridge = data.get("keyword_bridge", [])
                        if isinstance(kw_bridge, list) and kw_bridge:
                            st.markdown(
                                t(
                                    "#### 🔑 Eksik Anahtar Kelime Köprüsü",
                                    "#### 🔑 Missing Keyword Bridge",
                                )
                            )
                            for item in kw_bridge:
                                with st.container(border=True):
                                    st.markdown(
                                        f"**{t('Eksik Kelime', 'Keyword')}:** `{item.get('keyword', '')}`"
                                        f"  |  **{t('Eklenecek Bölüm', 'Section')}:**"
                                        f" {item.get('where_to_add', '')}"
                                    )
                                    st.caption(
                                        f"💡 {t('Örnek cümle', 'Example')}: *{item.get('example_sentence', '')}*"
                                    )

                        st.markdown(
                            t(
                                "#### Güçlendirilebilecek Cümleler",
                                "#### Bullet Point Improvements",
                            )
                        )
                        for item in data.get("bullet_improvements", []):
                            with st.expander(
                                f"{t('Örnek', 'Example')}: {item.get('original', '')[:65]}..."
                            ):
                                st.write(f"**{t('Mevcut', 'Original')}:** {item.get('original', '')}")
                                st.write(f"**{t('Önerilen', 'Improved')}:** {item.get('improved', '')}")
                                st.caption(f"💡 {item.get('reason', '')}")

                        questions = data.get("interview_questions", [])
                        if isinstance(questions, list) and questions:
                            st.markdown(
                                t(
                                    "#### 🎤 Mülakatta Sorulması Muhtemel Sorular",
                                    "#### 🎤 Likely Interview Questions",
                                )
                            )
                            for idx, q in enumerate(questions, start=1):
                                with st.expander(
                                    f"{idx}. {t('Soru', 'Question')}: {q.get('question', '')}"
                                ):
                                    st.markdown(
                                        f"**{t('Neden soruluyor?', 'Why asked?')}** {q.get('why_asked', '')}"
                                    )

                        st.markdown(
                            t("#### Acil Aksiyon Planı", "#### Priority Action Plan")
                        )
                        for i, step in enumerate(data.get("action_plan", []), 1):
                            st.write(f"{i}. {step}")

        # ==========================================================================
        # GERÇEKÇİ MÜLAKAT SİMÜLATÖRÜ (SESLİ + YAZILI)
        # ==========================================================================
        st.divider()
        st.subheader(
            t(
                "🎤 Gerçekçi Mülakat Simülatörü (Sesli & Yazılı)",
                "🎤 Realistic Mock Interview Simulator (Voice & Text)",
            )
        )

        if "last_analysis" not in st.session_state:
            st.info(
                t(
                    "Önce yukarıdan CV'nizi yükleyip analiz edin; ardından burada CV'nize ve hedef iş ilanınıza özel gerçekçi bir mülakat simülasyonu başlatabilirsiniz.",
                    "Analyze your resume above first to unlock your tailored voice & text mock interview simulator.",
                )
            )
        else:
            if "mock_active" not in st.session_state:
                st.session_state["mock_active"] = False
                st.session_state["mock_finished"] = False
                st.session_state["mock_history"] = []
                st.session_state["mock_evaluations"] = []
                st.session_state["mock_q_index"] = 0
                st.session_state["mock_total_q"] = 5
                st.session_state["mock_report"] = None

            if not st.session_state["mock_active"]:
                with st.container(border=True):
                    st.markdown(
                        t("##### ⚙️ Mülakat Ayarları", "##### ⚙️ Interview Settings")
                    )
                    sc1, sc2, sc3 = st.columns(3)
                    m_type = sc1.selectbox(
                        t("Mülakat Türü", "Interview Type"),
                        options=[
                            "Karma (İK + Teknik)",
                            "İK / Davranışsal",
                            "Teknik / Rol Bazlı",
                        ],
                    )
                    m_style = sc2.selectbox(
                        t("Mülakatçı Tavrı", "Interviewer Style"),
                        options=[
                            "Gerçekçi Kurumsal",
                            "Destekleyici İK Koçu",
                            "Zorlayıcı Teknik Lider",
                        ],
                    )
                    m_count = sc3.selectbox(
                        t("Soru Sayısı", "Number of Questions"),
                        options=[3, 5, 7],
                        index=1,
                    )

                    if st.button(
                        t("🎬 Mülakatı Başlat", "🎬 Start Interview"),
                        type="primary",
                        use_container_width=True,
                    ):
                        st.session_state["mock_type"] = m_type
                        st.session_state["mock_style"] = m_style
                        st.session_state["mock_total_q"] = int(m_count)
                        st.session_state["mock_history"] = []
                        st.session_state["mock_evaluations"] = []
                        st.session_state["mock_q_index"] = 0
                        st.session_state["mock_finished"] = False
                        st.session_state["mock_report"] = None

                        with st.spinner(
                            t(
                                "Mülakatçı odaya bağlanıyor ve ilk soruyu hazırlıyor...",
                                "Interviewer is joining and preparing your first question...",
                            )
                        ):
                            first_turn = run_mock_interview_turn(
                                cv_text=st.session_state.get("last_cv_text", ""),
                                job_desc=st.session_state.get("last_job_desc", ""),
                                seniority=st.session_state.get("last_seniority", "Genel"),
                                interview_type=m_type,
                                interviewer_style=m_style,
                                total_questions=int(m_count),
                                question_index=0,
                                history=[],
                                user_answer="",
                                lang=LANG,
                            )
                        if first_turn["success"]:
                            msg = first_turn["data"].get("interviewer_message", "")
                            st.session_state["mock_history"].append(
                                {"role": "interviewer", "content": msg}
                            )
                            st.session_state["mock_q_index"] = 1
                            st.session_state["mock_active"] = True
                            st.rerun()
                        else:
                            st.error(first_turn["error"])

            if st.session_state["mock_active"] or st.session_state["mock_finished"]:
                total_q = st.session_state["mock_total_q"]
                evals = st.session_state["mock_evaluations"]
                avg_live = (
                    int(sum(e.get("score", 0) for e in evals) / max(1, len(evals)))
                    if evals
                    else None
                )

                top_l, top_m, top_r = st.columns([2, 1, 1])
                shown_q = min(st.session_state["mock_q_index"], total_q)
                top_l.caption(
                    f"**{st.session_state.get('mock_type', 'Mülakat')}** | "
                    f"{st.session_state.get('mock_style', '')} | "
                    f"{t('Soru', 'Question')} **{shown_q} / {total_q}**"
                )
                if avg_live is not None:
                    top_m.metric(
                        t("Anlık Ortalama", "Live Average"), f"{avg_live} / 100"
                    )
                if top_r.button(
                    t("🔄 Yeni Mülakat", "🔄 New Interview"),
                    use_container_width=True,
                ):
                    st.session_state["mock_active"] = False
                    st.session_state["mock_finished"] = False
                    st.session_state["mock_history"] = []
                    st.session_state["mock_evaluations"] = []
                    st.session_state["mock_q_index"] = 0
                    st.session_state["mock_report"] = None
                    st.rerun()

                st.progress(len(evals) / max(1, total_q))

                for idx, h in enumerate(st.session_state["mock_history"]):
                    if h["role"] == "interviewer":
                        with st.chat_message("assistant"):
                            st.markdown(h["content"])
                            if st.toggle(
                                t("🔊 Soruyu Sesli Dinle", "🔊 Listen to Question"),
                                key=f"tts_toggle_{idx}",
                                value=(idx == len(st.session_state["mock_history"]) - 1),
                            ):
                                audio_bytes = text_to_speech_bytes(
                                    h["content"], lang=LANG
                                )
                                if audio_bytes:
                                    st.audio(audio_bytes, format="audio/mp3")
                    else:
                        with st.chat_message("user"):
                            st.markdown(h["content"])

                if evals and not st.session_state["mock_finished"]:
                    last_ev = evals[-1]
                    with st.expander(
                        f"📊 {t('Son Cevap Puanı', 'Last Answer Score')}: {last_ev.get('score', 0)}/100 — {t('Koç Notunu Gör', 'View Coach Note')}",
                        expanded=True,
                    ):
                        st.write(f"**✅ {t('Güçlü', 'Strength')}:** {last_ev.get('strength', '')}")
                        st.write(f"**⚠️ {t('Eksik', 'Missing')}:** {last_ev.get('missing', '')}")
                        st.caption(f"💡 **{t('İpucu', 'Tip')}:** {last_ev.get('better_tip', '')}")

                if st.session_state["mock_active"] and not st.session_state["mock_finished"]:
                    input_mode = st.radio(
                        t("Cevap Verme Yöntemi:", "Answer Mode:"),
                        options=[
                            t("✍️ Yazılı Cevap", "✍️ Text Answer"),
                            t("🎙️ Sesli Cevap (Mikrofon)", "🎙️ Voice Answer (Mic)"),
                        ],
                        horizontal=True,
                        key="mock_input_mode",
                    )

                    cand_ans = ""
                    submitted = False

                    if input_mode.startswith("✍️"):
                        with st.form("mock_answer_form", clear_on_submit=True):
                            cand_ans = st.text_area(
                                t("Cevabınızı yazın:", "Type your answer:"),
                                height=120,
                                placeholder=t(
                                    "Gerçek bir mülakattaymış gibi net, örnekli ve STAR formatında yanıtlayın...",
                                    "Answer clearly using examples and the STAR format...",
                                ),
                            )
                            submitted = st.form_submit_button(
                                t("📤 Cevabı Gönder", "📤 Submit Answer"),
                                type="primary",
                                use_container_width=True,
                            )
                    else:
                        st.caption(
                            t(
                                "Mikrofon simgesine basıp cevabınızı konuşun, bitince **Sesli Cevabı Metne Çevir & Gönder** butonuna tıklayın.",
                                "Click the mic icon to record your answer, then click **Transcribe & Submit**.",
                            )
                        )
                        audio_val = st.audio_input(
                            t("Cevabınızı kaydedin:", "Record your answer:"),
                            key=f"mock_audio_{st.session_state['mock_q_index']}",
                        )
                        if st.button(
                            t(
                                "🎙️ Sesli Cevabı Metne Çevir & Gönder",
                                "🎙️ Transcribe & Submit Voice Answer",
                            ),
                            type="primary",
                            use_container_width=True,
                        ):
                            if audio_val is None:
                                st.warning(
                                    t(
                                        "Lütfen önce mikrofonla bir ses kaydı alın.",
                                        "Please record an audio answer first.",
                                    )
                                )
                            else:
                                with st.spinner(
                                    t(
                                        "Sesiniz yazıya dökülüyor...",
                                        "Transcribing your audio...",
                                    )
                                ):
                                    tr_res = transcribe_audio_with_gemini(
                                        audio_bytes=audio_val.getvalue(),
                                        mime_type=audio_val.type or "audio/wav",
                                        lang=LANG,
                                    )
                                if tr_res["success"]:
                                    cand_ans = tr_res["text"]
                                    submitted = True
                                else:
                                    st.error(tr_res["error"])

                    if submitted:
                        if not cand_ans.strip():
                            st.warning(
                                t(
                                    "Lütfen göndermeden önce bir cevap verin.",
                                    "Please provide an answer before submitting.",
                                )
                            )
                        else:
                            current_q_idx = st.session_state["mock_q_index"]
                            st.session_state["mock_history"].append(
                                {"role": "candidate", "content": cand_ans.strip()}
                            )
                            with st.spinner(
                                t(
                                    "Cevabınız değerlendiriliyor...",
                                    "Evaluating your answer...",
                                )
                            ):
                                turn_res = run_mock_interview_turn(
                                    cv_text=st.session_state.get("last_cv_text", ""),
                                    job_desc=st.session_state.get("last_job_desc", ""),
                                    seniority=st.session_state.get("last_seniority", "Genel"),
                                    interview_type=st.session_state.get("mock_type", "Karma"),
                                    interviewer_style=st.session_state.get(
                                        "mock_style", "Gerçekçi Kurumsal"
                                    ),
                                    total_questions=total_q,
                                    question_index=current_q_idx,
                                    history=st.session_state["mock_history"][:-1],
                                    user_answer=cand_ans.strip(),
                                    lang=LANG,
                                )
                            if turn_res["success"]:
                                t_data = turn_res["data"]
                                ev = t_data.get("evaluation")
                                if isinstance(ev, dict):
                                    st.session_state["mock_evaluations"].append(ev)

                                interviewer_msg = t_data.get("interviewer_message", "")
                                if interviewer_msg:
                                    st.session_state["mock_history"].append(
                                        {"role": "interviewer", "content": interviewer_msg}
                                    )

                                if current_q_idx >= total_q:
                                    st.session_state["mock_active"] = False
                                    st.session_state["mock_finished"] = True
                                    with st.spinner(
                                        t(
                                            "Final mülakat karneniz hazırlanıyor...",
                                            "Generating your final interview report...",
                                        )
                                    ):
                                        rep_res = generate_mock_interview_report(
                                            cv_text=st.session_state.get("last_cv_text", ""),
                                            job_desc=st.session_state.get("last_job_desc", ""),
                                            seniority=st.session_state.get(
                                                "last_seniority", "Genel"
                                            ),
                                            interview_type=st.session_state.get(
                                                "mock_type", "Karma"
                                            ),
                                            evaluations=st.session_state["mock_evaluations"],
                                            history=st.session_state["mock_history"],
                                            lang=LANG,
                                        )
                                        if rep_res["success"]:
                                            st.session_state["mock_report"] = rep_res["report"]
                                else:
                                    st.session_state["mock_q_index"] = current_q_idx + 1
                                st.rerun()
                            else:
                                st.error(turn_res["error"])

            if st.session_state.get("mock_finished") and st.session_state.get("mock_report"):
                rep = st.session_state["mock_report"]
                st.divider()
                st.markdown(
                    t("### 🏆 Final Mülakat Karneniz", "### 🏆 Final Interview Report")
                )
                rc1, rc2 = st.columns(2)
                rc1.metric(
                    t("Genel Mülakat Puanı", "Overall Interview Score"),
                    f"{rep.get('overall_score', 0)} / 100",
                )
                rc2.metric(
                    t("İK Kararı", "Hiring Decision"),
                    rep.get("decision", t("Değerlendirildi", "Evaluated")),
                )

                st.info(rep.get("executive_summary", ""))

                crit = rep.get("criteria", {})
                if isinstance(crit, dict) and crit:
                    cc1, cc2, cc3, cc4 = st.columns(4)
                    cc1.metric(t("İletişim", "Communication"), f"{crit.get('communication', 0)}")
                    cc2.metric(t("Teknik Derinlik", "Technical Depth"), f"{crit.get('technical_depth', 0)}")
                    cc3.metric(t("STAR Yapısı", "STAR Structure"), f"{crit.get('star_structure', 0)}")
                    cc4.metric(t("Rol Uyumu", "Role Fit"), f"{crit.get('role_fit', 0)}")

                st.markdown(f"**{t('🌟 Güçlü Yönleriniz', '🌟 Key Strengths')}**")
                for s in rep.get("top_strengths", []):
                    st.write(f"- ✅ {s}")

                st.markdown(
                    f"**{t('🔧 Geliştirmeniz Gereken Alanlar', '🔧 Areas to Improve')}**"
                )
                for imp in rep.get("improvement_areas", []):
                    st.write(f"- ⚠️ {imp}")

                if rep.get("next_prep_step"):
                    st.success(
                        f"**{t('🎯 Bir Sonraki Adım', '🎯 Next Step')}:** {rep['next_prep_step']}"
                    )

        # ==========================================================================
        # İK'CIYA SOR SOHBET ASİSTANI
        # ==========================================================================
        st.divider()
        st.subheader(
            t(
                "💬 İK'cıya Sor (Ön Yazı / LinkedIn / Mülakat Koçu)",
                "💬 Ask HR Coach (Cover Letter / LinkedIn / Prep)",
            )
        )

        if "last_cv_text" not in st.session_state:
            st.info(
                t(
                    "Önce yukarıdan CV'nizi yükleyip **CV'yi Analiz Et** butonuna basın; ardından burada yapay zeka İK danışmanınızla sohbet edebilirsiniz.",
                    "Upload and analyze your resume above first to chat with your AI HR coach here.",
                )
            )
        else:
            if "hr_chat" not in st.session_state:
                st.session_state["hr_chat"] = []

            st.caption(
                t(
                    "Hızlı başlangıç için birine tıklayabilir veya aşağıya kendi sorunuzu yazabilirsiniz:",
                    "Click a quick action or ask your own question below:",
                )
            )
            qc1, qc2, qc3 = st.columns(3)
            quick_prompt = None
            if qc1.button(
                t("✉️ Ön Yazı (Cover Letter) Yaz", "✉️ Write Cover Letter"),
                use_container_width=True,
            ):
                quick_prompt = t(
                    "Bu CV ve varsa hedef iş ilanına uygun, doğrudan gönderebileceğim kısa ve etkileyici bir ön yazı (cover letter) yaz.",
                    "Write a concise, compelling cover letter tailored to this resume and target job description.",
                )
            if qc2.button(
                t("💼 LinkedIn 'Hakkımda' Oluştur", "💼 Generate LinkedIn About"),
                use_container_width=True,
            ):
                quick_prompt = t(
                    "Bu CV'ye göre LinkedIn profilim için profesyonel, samimi ve anahtar kelime açısından güçlü bir 'Hakkımda' (About) yazısı hazırla.",
                    "Write a professional, engaging, keyword-rich LinkedIn 'About' section based on this resume.",
                )
            if qc3.button(
                t("🎯 Mülakata Hazırlık İpuçları", "🎯 Interview Pitch Tips"),
                use_container_width=True,
            ):
                quick_prompt = t(
                    "Bu CV ile mülakata girersem kendimi 1 dakikada nasıl tanıtmalıyım? Bana hazır bir 'Bize kendinden bahset' cevabı yaz.",
                    "Write a ready-to-use 1-minute 'Tell me about yourself' pitch based on this resume.",
                )

            for msg in st.session_state["hr_chat"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            user_input = st.chat_input(
                t(
                    "Örn: X projemi daha teknik bir dille nasıl anlatırım?",
                    "e.g. How can I explain project X more technically?",
                )
            )
            active_prompt = quick_prompt or user_input

            if active_prompt:
                st.session_state["hr_chat"].append(
                    {"role": "user", "content": active_prompt}
                )
                with st.chat_message("user"):
                    st.markdown(active_prompt)

                with st.chat_message("assistant"):
                    with st.spinner(
                        t(
                            "İK danışmanınız yanıt hazırlıyor...",
                            "Your HR coach is drafting a response...",
                        )
                    ):
                        chat_res = ask_hr_assistant(
                            cv_text=st.session_state["last_cv_text"],
                            job_desc=st.session_state.get("last_job_desc", ""),
                            seniority=st.session_state.get("last_seniority", "Genel"),
                            user_question=active_prompt,
                            chat_history=st.session_state["hr_chat"][:-1],
                            lang=LANG,
                        )
                        if chat_res["success"]:
                            st.markdown(chat_res["answer"])
                            st.session_state["hr_chat"].append(
                                {"role": "assistant", "content": chat_res["answer"]}
                            )
                        else:
                            st.error(chat_res["error"])
