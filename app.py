import html
from ai_analyzer import (
    analyze_cv_with_ai,
    ask_hr_assistant,
    extract_cv_to_template_json,
)
from parser import extract_text_from_cv
from pdf_report import generate_pdf_report, generate_templated_cv_pdf
import plotly.graph_objects as go
from rules import run_rule_checks
import streamlit as st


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
        "İletişim & Format",
        "Bölüm Tamamlığı",
        "Anahtar Kelime Uyumu",
        "AI Etki / Cümle Gücü",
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
            name="ATS Profiliniz",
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


def render_cv_preview_html(template: dict, style: str) -> str:
    """Seçilen şablona göre A4 görünümlü canlı HTML/CSS CV önizlemesi üretir."""
    if style == "Minimalist Teknik":
        primary, accent, use_banner, stripe = "#0F172A", "#2563EB", False, "none"
    elif style == "Yönetici":
        primary, accent, use_banner, stripe = "#1E293B", "#0F766E", False, "6px solid #0F766E"
    else:  # Modern Klasik
        primary, accent, use_banner, stripe = "#0F172A", "#1E3A8A", True, "none"

    esc = lambda x: html.escape(str(x or ""))
    name = esc(template.get("full_name") or "AD SOYAD").upper()
    title = esc(template.get("title") or "")
    contacts = [
        esc(template.get(k))
        for k in ("email", "phone", "location", "linkedin", "github")
        if str(template.get(k) or "").strip()
    ]
    contact_line = " &nbsp;|&nbsp; ".join(contacts)

    if use_banner:
        header_html = f"""
        <div style="background:{accent}; color:#FFFFFF; padding:18px 22px; text-align:center; border-radius:4px 4px 0 0;">
            <div style="font-size:20px; font-weight:800; letter-spacing:0.6px;">{name}</div>
            {f'<div style="font-size:12px; opacity:0.92; margin-top:3px;">{title}</div>' if title else ''}
            {f'<div style="font-size:10px; opacity:0.88; margin-top:5px;">{contact_line}</div>' if contact_line else ''}
        </div>
        """
    else:
        header_html = f"""
        <div style="padding:18px 24px 10px 24px; border-bottom:2px solid {accent};">
            <div style="font-size:21px; font-weight:800; color:{primary};">{name}</div>
            {f'<div style="font-size:12px; font-weight:600; color:{accent}; margin-top:2px;">{title}</div>' if title else ''}
            {f'<div style="font-size:10px; color:#475569; margin-top:4px;">{contact_line}</div>' if contact_line else ''}
        </div>
        """

    def sec_title(t):
        return f'<div style="font-size:11px; font-weight:800; color:{accent}; text-transform:uppercase; border-bottom:1px solid #CBD5E1; padding-bottom:2px; margin:12px 0 6px 0;">{t}</div>'

    body_parts = []
    if str(template.get("summary") or "").strip():
        body_parts.append(sec_title("Özet") + f'<div style="font-size:10.5px; color:#1E293B; line-height:1.45;">{esc(template["summary"])}</div>')

    exp_list = [e for e in (template.get("experience") or []) if isinstance(e, dict) and (e.get("role") or e.get("company"))]
    if exp_list:
        exp_html = sec_title("Deneyim")
        for e in exp_list:
            role, comp, dates = esc(e.get("role")), esc(e.get("company")), esc(e.get("dates"))
            head = f"{role} - {comp}" if (role and comp) else (role or comp)
            bullets_html = "".join(
                f'<li style="margin-bottom:2px;">{esc(b.strip().lstrip("-*• ").strip())}</li>'
                for b in str(e.get("bullets") or "").splitlines()
                if b.strip().lstrip("-*• ").strip()
            )
            exp_html += f"""
            <div style="margin-bottom:7px;">
                <div style="display:flex; justify-content:space-between; font-size:11px; font-weight:700; color:{primary};">
                    <span>{head}</span><span style="font-weight:400; font-style:italic; color:#64748B; font-size:10px;">{dates}</span>
                </div>
                {f'<ul style="margin:3px 0 0 16px; padding:0; font-size:10px; color:#334155; line-height:1.4;">{bullets_html}</ul>' if bullets_html else ''}
            </div>
            """
        body_parts.append(exp_html)

    edu_list = [ed for ed in (template.get("education") or []) if isinstance(ed, dict) and (ed.get("school") or ed.get("degree"))]
    if edu_list:
        edu_html = sec_title("Eğitim")
        for ed in edu_list:
            school, deg, dates, det = esc(ed.get("school")), esc(ed.get("degree")), esc(ed.get("dates")), esc(ed.get("details"))
            edu_html += f"""
            <div style="margin-bottom:5px;">
                <div style="display:flex; justify-content:space-between; font-size:10.8px; font-weight:700; color:{primary};">
                    <span>{school or deg}</span><span style="font-weight:400; font-style:italic; color:#64748B; font-size:10px;">{dates}</span>
                </div>
                {f'<div style="font-size:10px; color:#334155;">{deg}</div>' if (school and deg) else ''}
                {f'<div style="font-size:9.5px; color:#64748B; font-style:italic;">{det}</div>' if det else ''}
            </div>
            """
        body_parts.append(edu_html)

    proj_list = [p for p in (template.get("projects") or []) if isinstance(p, dict) and p.get("name")]
    if proj_list:
        p_html = sec_title("Projeler")
        for p in proj_list:
            pname, tech, desc = esc(p.get("name")), esc(p.get("tech")), esc(p.get("description"))
            p_html += f"""
            <div style="margin-bottom:5px; font-size:10px; color:#334155;">
                <span style="font-weight:700; color:{primary};">{pname}</span>{f' <span style="color:#64748B;">({tech})</span>' if tech else ''}
                {f'<div style="margin-top:1px; line-height:1.38;">- {desc}</div>' if desc else ''}
            </div>
            """
        body_parts.append(p_html)

    if str(template.get("skills") or "").strip():
        body_parts.append(sec_title("Yetkinlikler") + f'<div style="font-size:10px; color:#1E293B; line-height:1.4;">{esc(template["skills"])}</div>')

    if str(template.get("certificates") or "").strip():
        certs_html = "".join(
            f'<li style="margin-bottom:1px;">{esc(c.strip().lstrip("-*• ").strip())}</li>'
            for c in str(template.get("certificates")).splitlines()
            if c.strip().lstrip("-*• ").strip()
        )
        body_parts.append(sec_title("Sertifikalar ve Eğitimler") + f'<ul style="margin:2px 0 0 16px; padding:0; font-size:10px; color:#334155;">{certs_html}</ul>')

    return f"""
    <div style="background:#FFFFFF; color:#0F172A; border:1px solid #CBD5E1; border-left:{stripe}; border-radius:6px; box-shadow:0 8px 24px rgba(0,0,0,0.12); overflow:hidden; font-family: Arial, Helvetica, sans-serif;">
        {header_html}
        <div style="padding:10px 24px 20px 24px;">
            {''.join(body_parts)}
        </div>
    </div>
    """


st.set_page_config(
    page_title="ATS CV Analiz Aracı", page_icon="📄", layout="wide"
)
st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.8rem;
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
        margin-bottom: 0.9rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.6rem 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #E2E8F0;
        margin: 0 0 1.2rem 0;
        max-width: 720px;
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

<div class="hero-banner">
    <div class="hero-badge">⚡ Yapay Zeka Destekli HR Tech Aracı</div>
    <h1 class="hero-title">Akıllı ATS CV Analiz &amp; Uyumluluk Sistemi</h1>
    <p class="hero-subtitle">
        CV'nizi PDF olarak yükleyin; <strong>kural tabanlı ATS kontrolleri</strong> ve
        <strong>yapay zeka değerlendirmesi</strong> ile eleme filtrelerinden geçip
        geçemeyeceğinizi saniyeler içinde öğrenin.
    </p>
    <div class="hero-pills">
        <span class="hero-pill">✅ Kural Tabanlı Tarama</span>
        <span class="hero-pill">🤖 AI Cümle Güçlendirme</span>
        <span class="hero-pill">🔒 Verileriniz Saklanmaz (KVKK Dostu)</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.divider()

col_left, col_right = st.columns([1, 1.3], gap="large")

with col_left:
    st.subheader("1. Bilgileri Girin")
    uploaded_file = st.file_uploader(
        "CV'nizi yükleyin (PDF, DOCX, PNG, JPG)",
        type=["pdf", "docx", "png", "jpg", "jpeg"],
    )

    job_desc = st.text_area(
        "Hedef İş İlanı (İsteğe Bağlı)",
        height=220,
        placeholder=(
            "Başvuracağınız iş ilanının gereksinimler kısmını buraya"
            " yapıştırırsanız anahtar kelime uyumu çok daha net hesaplanır..."
        ),
    )
    seniority = st.selectbox(
        "🎯 Hedef Deneyim Seviyesi",
        options=[
            "Stajyer / Yeni Mezun",
            "Junior (0-2 yıl)",
            "Mid-Level (2-5 yıl)",
            "Senior (5+ yıl)",
        ],
        index=0,
        help="Yapay zeka değerlendirmesini bu seviyeye göre adil şekilde yapar.",
    )

    use_ai = st.checkbox("Yapay Zeka (Gemini) ile Detaylı Yorumla", value=True)
    analyze_btn = st.button(
        "🚀 CV'yi Analiz Et", type="primary", use_container_width=True
    )

if analyze_btn:
    if uploaded_file is None:
        st.warning("Lütfen önce bir PDF, DOCX veya görsel dosyası yükleyin.")
    else:
        with st.spinner("CV okunuyor ve ATS kuralları çalıştırılıyor..."):
            parsed = extract_text_from_cv(uploaded_file)

        if not parsed["success"]:
            st.error(parsed["error"])
            st.session_state.pop("last_analysis", None)
        elif parsed.get("word_count", 0) < 30:
            st.warning(
                "Yüklenen dosyadan çok az metin okundu (30 kelimeden az). "
                "Lütfen okunaklı ve eksiksiz bir CV yüklediğinizden emin olun."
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
                    "Yapay zeka CV'nizi kıdemli bir İK yöneticisi gibi inceliyor..."
                ):
                    ai_result = analyze_cv_with_ai(
                        cv_text=parsed["text"],
                        job_desc=job_desc,
                        seniority=seniority,
                    )

            if ai_result and ai_result["success"]:
                ai_score = int(ai_result["data"].get("ai_score", rule_score))
                final_score = int((rule_score * 0.4) + (ai_score * 0.6))
                verdict = ai_result["data"].get("verdict", "Riskli")
            else:
                final_score = rule_score
                if final_score >= 75:
                    verdict = "Geçer"
                elif final_score >= 50:
                    verdict = "Riskli"
                else:
                    verdict = "Geçmez"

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
            st.session_state.pop("cv_template", None)

with col_right:
    st.subheader("2. Analiz Sonuçları")

    if "last_analysis" not in st.session_state:
        st.info(
            "Sol taraftan CV'nizi yükleyip **CV'yi Analiz Et** butonuna"
            " tıklayın."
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
                "🔍 Görsel / taranmış içerik tespit edildi ve **Gemini"
                " Vision OCR** ile metne dönüştürüldü."
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Genel ATS Skoru", f"{final_score} / 100")
        m2.metric("Kural Skoru", f"{rule_score} / 100")
        m3.metric("Durum", verdict)

        if final_score >= 75:
            st.success(
                "Tebrikler! CV'nizin ATS filtrelerinden geçme ihtimali"
                " **yüksek**."
            )
        elif final_score >= 50:
            st.warning(
                "Dikkat! CV'niz **riskli** bölgede. Aşağıdaki eksikleri"
                " tamamlamak şansınızı ciddi artırır."
            )
        else:
            st.error(
                "CV'niz mevcut haliyle ATS'de **elenme riski** taşıyor."
                " Acil düzenleme önerilerine göz atın."
            )

        st.progress(final_score / 100)

        st.markdown("#### 📊 Kriter Bazlı ATS Dağılımı")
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

        pdf_bytes = generate_pdf_report(
            final_score=final_score,
            rule_score=rule_score,
            verdict=verdict,
            rule_result=rule_result,
            ai_result=ai_result,
        )
        st.download_button(
            label="📥 Analiz Raporunu İndir (PDF)",
            data=pdf_bytes,
            file_name="ATS_Analiz_Raporu.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        tab1, tab2, tab3, tab4 = st.tabs([
            "✅ Kural Tabanlı Kontroller",
            "🤖 Yapay Zeka Yorumu",
            "✨ Şablonlu CV Oluşturucu",
            "📄 Okunan Metin",
        ])

        with tab1:
            st.markdown("#### İletişim Bilgileri")
            c = rule_result["contact"]
            st.write(f"{'✅' if c['email'] else '❌'} E-posta adresi")
            st.write(f"{'✅' if c['phone'] else '❌'} Telefon numarası")
            st.write(f"{'✅' if c['linkedin'] else '❌'} LinkedIn bağlantısı")
            st.write(f"{'✅' if c['github'] else '❌'} GitHub bağlantısı")

            st.markdown("#### Biçim ve Uzunluk")
            f = rule_result["format"]
            st.write(
                f"{'✅' if f['length_ok'] else '⚠️'} Kelime sayısı:"
                f" **{f['word_count']}** (İdeal: 150–950)"
            )
            st.write(
                f"{'✅' if f['pages_ok'] else '⚠️'} Sayfa sayısı:"
                f" **{f['page_count']}** (İdeal: 1–2)"
            )

            st.markdown("#### Standart Bölüm Başlıkları")
            s = rule_result["sections"]
            if s["found"]:
                st.write("**Bulunanlar:** " + ", ".join(s["found"]))
            if s["missing"]:
                st.write("**Eksik Olanlar:** " + ", ".join(s["missing"]))

            if has_job_desc:
                st.markdown("#### İş İlanı Anahtar Kelime Eşleşmesi")
                k = rule_result["keywords"]
                st.write(f"**Eşleşme Oranı:** %{k['match_rate']}")
                if k["matched"]:
                    st.write("**Eşleşenler:** " + ", ".join(k["matched"]))
                if k["missing"]:
                    st.write(
                        "**Eksik Görünebilenler:** " + ", ".join(k["missing"])
                    )

        with tab2:
            if not saved_use_ai:
                st.info("Yapay zeka analizi seçeneği kapalı.")
            elif ai_result and not ai_result["success"]:
                st.error(ai_result["error"])
            elif ai_result and ai_result["success"]:
                data = ai_result["data"]

                first_imp = data.get("first_impression_6sec")
                if first_imp:
                    st.info(
                        f"**⏱️ İK'cının İlk 6 Saniye İzlenimi:**\n\n{first_imp}"
                    )

                st.markdown("#### Genel Değerlendirme")
                st.write(data.get("summary", ""))

                cat_scores = data.get("category_scores", {})
                if isinstance(cat_scores, dict) and cat_scores:
                    st.markdown("#### 📊 Kategori Bazlı İK Puanlaması")
                    labels = [
                        "Rol / Teknik Uyum",
                        "Ölçülebilir Etki",
                        "ATS Okunabilirliği",
                        "Akış ve Tutarlılık",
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
                    st.markdown("#### 🚩 Kırmızı Bayraklar & Dikkat Çeken Riskler")
                    for flag in red_flags:
                        st.warning(str(flag))

                st.markdown("#### Eksik Kritik Yetkinlikler")
                for skill in data.get("missing_skills", []):
                    st.write(f"- {skill}")

                kw_bridge = data.get("keyword_bridge", [])
                if isinstance(kw_bridge, list) and kw_bridge:
                    st.markdown("#### 🔑 Eksik Anahtar Kelime Köprüsü")
                    for item in kw_bridge:
                        with st.container(border=True):
                            st.markdown(
                                f"**Eksik Kelime:** `{item.get('keyword', '')}`"
                                f"  |  **Eklenecek Bölüm:**"
                                f" {item.get('where_to_add', '')}"
                            )
                            st.caption(
                                "💡 Örnek cümle:"
                                f" *{item.get('example_sentence', '')}*"
                            )

                st.markdown("#### Güçlendirilebilecek Cümleler")
                for item in data.get("bullet_improvements", []):
                    with st.expander(
                        f"Örnek: {item.get('original', '')[:65]}..."
                    ):
                        st.write(f"**Mevcut:** {item.get('original', '')}")
                        st.write(f"**Önerilen:** {item.get('improved', '')}")
                        st.caption(f"💡 {item.get('reason', '')}")

                questions = data.get("interview_questions", [])
                if isinstance(questions, list) and questions:
                    st.markdown("#### 🎤 Mülakatta Sorulması Muhtemel Sorular")
                    for idx, q in enumerate(questions, start=1):
                        with st.expander(
                            f"{idx}. Soru: {q.get('question', '')}"
                        ):
                            st.markdown(
                                f"**Neden soruluyor?** {q.get('why_asked', '')}"
                            )

                st.markdown("#### Acil Aksiyon Planı")
                for i, step in enumerate(data.get("action_plan", []), 1):
                    st.write(f"{i}. {step}")

        with tab3:
            st.markdown("#### ✨ Şablonlu Canlı CV Oluşturucu")
            st.caption(
                "Mevcut CV'nizi tek tıkla profesyonel bir şablona aktarın, "
                "soldan alanları düzenleyin ve sağdaki canlı A4 önizlemesini "
                "görerek doğrudan PDF olarak indirin."
            )

            top1, top2 = st.columns([1.2, 1])
            with top1:
                if st.button(
                    "🤖 Mevcut CV'mi Şablona Aktar (AI Otomatik Doldur)",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("CV bilgileriniz şablona aktarılıyor ve güçlendiriliyor..."):
                        ext_res = extract_cv_to_template_json(
                            cv_text=parsed["text"],
                            job_desc=st.session_state.get("last_job_desc", ""),
                            seniority=st.session_state.get("last_seniority", "Genel"),
                            ai_data=ai_result["data"] if (ai_result and ai_result.get("success")) else None,
                        )
                        if ext_res["success"]:
                            st.session_state["cv_template"] = ext_res["template"]
                            st.success("Şablon dolduruldu! Aşağıdan düzenleyebilirsiniz.")
                        else:
                            st.error(ext_res["error"])
            with top2:
                selected_style = st.selectbox(
                    "🎨 Şablon Tasarımı",
                    options=["Modern Klasik", "Minimalist Teknik", "Yönetici"],
                    index=0,
                )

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

            tpl = st.session_state["cv_template"]

            ed_col, prev_col = st.columns([1, 1.05], gap="medium")

            with ed_col:
                st.markdown("##### 📝 Bilgileri Düzenle")
                with st.expander("👤 Kişisel Bilgiler & Özet", expanded=True):
                    tpl["full_name"] = st.text_input("Ad Soyad", value=tpl.get("full_name", ""))
                    tpl["title"] = st.text_input("Unvan / Hedef Pozisyon", value=tpl.get("title", ""))
                    c1, c2 = st.columns(2)
                    tpl["email"] = c1.text_input("E-posta", value=tpl.get("email", ""))
                    tpl["phone"] = c2.text_input("Telefon", value=tpl.get("phone", ""))
                    tpl["location"] = st.text_input("Şehir / Ülke", value=tpl.get("location", ""))
                    l1, l2 = st.columns(2)
                    tpl["linkedin"] = l1.text_input("LinkedIn", value=tpl.get("linkedin", ""))
                    tpl["github"] = l2.text_input("GitHub", value=tpl.get("github", ""))
                    tpl["summary"] = st.text_area("Profesyonel Özet", value=tpl.get("summary", ""), height=90)

                with st.expander("💼 Deneyim", expanded=False):
                    for idx, exp in enumerate(tpl.get("experience", [])):
                        st.markdown(f"**Deneyim {idx + 1}**")
                        e1, e2 = st.columns(2)
                        exp["role"] = e1.text_input("Pozisyon", value=exp.get("role", ""), key=f"exp_role_{idx}")
                        exp["company"] = e2.text_input("Şirket / Kurum", value=exp.get("company", ""), key=f"exp_comp_{idx}")
                        exp["dates"] = st.text_input("Tarih", value=exp.get("dates", ""), key=f"exp_date_{idx}")
                        exp["bullets"] = st.text_area("Açıklamalar (her satıra 1 madde)", value=exp.get("bullets", ""), height=80, key=f"exp_bul_{idx}")
                    if st.button("➕ Deneyim Ekle"):
                        tpl["experience"].append({"role": "", "company": "", "dates": "", "bullets": ""})
                        st.rerun()

                with st.expander("🎓 Eğitim", expanded=False):
                    for idx, ed in enumerate(tpl.get("education", [])):
                        st.markdown(f"**Eğitim {idx + 1}**")
                        ed["school"] = st.text_input("Okul / Üniversite", value=ed.get("school", ""), key=f"edu_sch_{idx}")
                        ed1, ed2 = st.columns(2)
                        ed["degree"] = ed1.text_input("Bölüm / Derece", value=ed.get("degree", ""), key=f"edu_deg_{idx}")
                        ed["dates"] = ed2.text_input("Tarih", value=ed.get("dates", ""), key=f"edu_date_{idx}")
                        ed["details"] = st.text_input("Not / Ortalama (opsiyonel)", value=ed.get("details", ""), key=f"edu_det_{idx}")
                    if st.button("➕ Eğitim Ekle"):
                        tpl["education"].append({"degree": "", "school": "", "dates": "", "details": ""})
                        st.rerun()

                with st.expander("🚀 Projeler", expanded=False):
                    for idx, proj in enumerate(tpl.get("projects", [])):
                        st.markdown(f"**Proje {idx + 1}**")
                        p1, p2 = st.columns(2)
                        proj["name"] = p1.text_input("Proje Adı", value=proj.get("name", ""), key=f"proj_name_{idx}")
                        proj["tech"] = p2.text_input("Teknolojiler", value=proj.get("tech", ""), key=f"proj_tech_{idx}")
                        proj["description"] = st.text_area("Kısa Açıklama", value=proj.get("description", ""), height=65, key=f"proj_desc_{idx}")
                    if st.button("➕ Proje Ekle"):
                        tpl["projects"].append({"name": "", "tech": "", "description": ""})
                        st.rerun()

                with st.expander("🛠️ Yetkinlikler & Sertifikalar", expanded=False):
                    tpl["skills"] = st.text_area("Yetkinlikler (virgülle ayırın)", value=tpl.get("skills", ""), height=75)
                    tpl["certificates"] = st.text_area("Sertifikalar (her satıra 1 adet)", value=tpl.get("certificates", ""), height=75)

            with prev_col:
                st.markdown("##### 👁️ Canlı A4 Önizleme")
                preview_html = render_cv_preview_html(tpl, selected_style)
                st.markdown(preview_html, unsafe_allow_html=True)
                st.write("")
                templated_pdf_bytes = generate_templated_cv_pdf(tpl, selected_style)
                st.download_button(
                    label=f"📥 Bu Şablonla CV İndir ({selected_style} PDF)",
                    data=templated_pdf_bytes,
                    file_name=f"ATS_CV_{selected_style.replace(' ', '_')}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )

        with tab4:
            st.caption("ATS'lerin PDF dosyanızdan gördüğü ham metin:")
            st.text_area("Ham Metin", value=parsed["text"], height=300)

st.divider()
st.subheader("💬 İK'cıya Sor (Ön Yazı / LinkedIn / Mülakat Koçu)")

if "last_cv_text" not in st.session_state:
    st.info(
        "Önce yukarıdan CV'nizi yükleyip **CV'yi Analiz Et** butonuna basın; "
        "ardından burada yapay zeka İK danışmanınızla sohbet edebilirsiniz."
    )
else:
    if "hr_chat" not in st.session_state:
        st.session_state["hr_chat"] = []

    st.caption(
        "Hızlı başlangıç için birine tıklayabilir veya aşağıya kendi sorunuzu yazabilirsiniz:"
    )
    qc1, qc2, qc3 = st.columns(3)
    quick_prompt = None
    if qc1.button("✉️ Ön Yazı (Cover Letter) Yaz", use_container_width=True):
        quick_prompt = (
            "Bu CV ve varsa hedef iş ilanına uygun, doğrudan gönderebileceğim"
            " kısa ve etkileyici bir ön yazı (cover letter) yaz."
        )
    if qc2.button("💼 LinkedIn 'Hakkımda' Oluştur", use_container_width=True):
        quick_prompt = (
            "Bu CV'ye göre LinkedIn profilim için profesyonel, samimi ve"
            " anahtar kelime açısından güçlü bir 'Hakkımda' (About) yazısı"
            " hazırla."
        )
    if qc3.button("🎯 Mülakata Hazırlık İpuçları", use_container_width=True):
        quick_prompt = (
            "Bu CV ile mülakata girersem kendimi 1 dakikada nasıl"
            " tanıtmalıyım? Bana hazır bir 'Bize kendinden bahset' cevabı yaz."
        )

    for msg in st.session_state["hr_chat"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input(
        "Örn: X projemi daha teknik bir dille nasıl anlatırım?"
    )
    active_prompt = quick_prompt or user_input

    if active_prompt:
        st.session_state["hr_chat"].append(
            {"role": "user", "content": active_prompt}
        )
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            with st.spinner("İK danışmanınız yanıt hazırlıyor..."):
                chat_res = ask_hr_assistant(
                    cv_text=st.session_state["last_cv_text"],
                    job_desc=st.session_state.get("last_job_desc", ""),
                    seniority=st.session_state.get("last_seniority", "Genel"),
                    user_question=active_prompt,
                    chat_history=st.session_state["hr_chat"][:-1],
                )
                if chat_res["success"]:
                    st.markdown(chat_res["answer"])
                    st.session_state["hr_chat"].append(
                        {"role": "assistant", "content": chat_res["answer"]}
                    )
                else:
                    st.error(chat_res["error"])
