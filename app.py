import html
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
from pdf_report import generate_pdf_report, generate_templated_cv_pdf
import plotly.graph_objects as go
from rules import run_rule_checks
import streamlit as st


@st.cache_data(show_spinner=False, ttl=3600)
def cached_analyze_cv_with_ai(cv_text: str, job_desc: str, seniority: str):
    """Aynı CV + iş ilanı + seviye için 1 saat boyunca birebir aynı AI sonucunu döndürür."""
    return analyze_cv_with_ai(
        cv_text=cv_text,
        job_desc=job_desc,
        seniority=seniority,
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


st.set_page_config(
    page_title="ATS CV Analiz & Oluşturucu", page_icon="📄", layout="wide"
)
st.markdown(
    """
<style>
    .block-container {
        padding-top: 4.2rem;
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
    "🎯 ATS CV Analiz & İK Değerlendirme",
    type="primary" if st.session_state["app_mode"] == "analyzer" else "secondary",
    use_container_width=True,
):
    st.session_state["app_mode"] = "analyzer"
    st.rerun()
if nav2.button(
    "✨ Profesyonel CV Oluşturucu (Adım Adım Sihirbaz)",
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

    steps_info = [
        (1, "1. Şablon"),
        (2, "2. Kişisel"),
        (3, "3. Deneyim"),
        (4, "4. Eğitim"),
        (5, "5. Projeler & Yetkinlik"),
        (6, "6. İndir"),
    ]

    st.markdown(
        """
        <div class="hero-banner" style="padding:1.4rem 2rem; margin-bottom:1.2rem;">
            <div class="hero-badge">✨ Tam Ekran ATS CV Sihirbazı</div>
            <h1 class="hero-title" style="font-size:1.7rem;">Adım Adım Profesyonel CV Oluşturucu</h1>
            <p class="hero-subtitle" style="margin-bottom:0;">
                Bilgilerinizi adım adım girin veya mevcut CV'nizi tek tıkla içeri aktarın. Son adımda seçtiğiniz şablonla doğrudan PDF olarak indirebilirsiniz.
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
            st.subheader("1. Adım: Şablon Seçin & Hızlı Başlayın")
            st.write(
                "İsterseniz aşağıdan mevcut analiz ettiğiniz CV'yi tek tıkla "
                "tüm adımlara otomatik aktarabilir veya sıfırdan başlayabilirsiniz."
            )

            new_style = st.radio(
                "🎨 CV Şablon Tasarımı",
                options=["Modern Klasik", "Minimalist Teknik", "Yönetici"],
                index=["Modern Klasik", "Minimalist Teknik", "Yönetici"].index(style),
                horizontal=True,
            )
            if new_style != style:
                st.session_state["builder_style"] = new_style
                style = new_style

            st.write("")
            if "last_cv_text" in st.session_state:
                if st.button(
                    "🤖 Analiz Edilen CV'mi Tüm Adımlara Otomatik Doldur",
                    type="primary",
                    use_container_width=True,
                ):
                    last_analysis = st.session_state.get("last_analysis", {})
                    ai_res = last_analysis.get("ai_result")
                    with st.spinner("CV bilgileriniz yapay zeka ile tüm adımlara ayrıştırılıyor..."):
                        ext_res = extract_cv_to_template_json(
                            cv_text=st.session_state["last_cv_text"],
                            job_desc=st.session_state.get("last_job_desc", ""),
                            seniority=st.session_state.get("last_seniority", "Genel"),
                            ai_data=ai_res["data"] if (ai_res and ai_res.get("success")) else None,
                        )
                        if ext_res["success"]:
                            st.session_state["cv_template"] = ext_res["template"]
                            st.success("Tüm bilgiler şablona aktarıldı! Şimdi 'Devam Et' butonuna tıklayın.")
                            st.rerun()
                        else:
                            st.error(ext_res["error"])
            else:
                st.info(
                    "İpucu: Önce **ATS CV Analiz** modunda bir CV yüklerseniz, "
                    "tüm bilgileri buraya tek tıkla otomatik aktarabilirsiniz."
                )

        elif step == 2:
            st.subheader("2. Adım: Kişisel Bilgiler & Profesyonel Özet")
            tpl["full_name"] = st.text_input("Ad Soyad *", value=tpl.get("full_name", ""))
            tpl["title"] = st.text_input(
                "Hedef Unvan / Pozisyon",
                value=tpl.get("title", ""),
                placeholder="Örn: Yönetim Bilişim Sistemleri Öğrencisi / Veri Analisti",
            )
            c1, c2 = st.columns(2)
            tpl["email"] = c1.text_input("E-posta *", value=tpl.get("email", ""))
            tpl["phone"] = c2.text_input("Telefon *", value=tpl.get("phone", ""))
            tpl["location"] = st.text_input(
                "Şehir / Ülke",
                value=tpl.get("location", ""),
                placeholder="Örn: İstanbul, Türkiye",
            )
            l1, l2 = st.columns(2)
            tpl["linkedin"] = l1.text_input(
                "LinkedIn", value=tpl.get("linkedin", ""), placeholder="linkedin.com/in/..."
            )
            tpl["github"] = l2.text_input(
                "GitHub", value=tpl.get("github", ""), placeholder="github.com/..."
            )
            tpl["summary"] = st.text_area(
                "Profesyonel Özet (2-3 cümle)",
                value=tpl.get("summary", ""),
                height=120,
                placeholder="Kendinizi, güçlü yönlerinizi ve kariyer hedefinizi kısaca özetleyin...",
            )

        elif step == 3:
            st.subheader("3. Adım: İş & Staj Deneyimleri")
            for idx, exp in enumerate(tpl.get("experience", [])):
                with st.container(border=True):
                    h1, h2 = st.columns([4, 1])
                    h1.markdown(f"**Deneyim {idx + 1}**")
                    if len(tpl["experience"]) > 1 and h2.button("🗑️ Sil", key=f"del_exp_{idx}"):
                        tpl["experience"].pop(idx)
                        st.rerun()
                    e1, e2 = st.columns(2)
                    exp["role"] = e1.text_input("Pozisyon / Rol", value=exp.get("role", ""), key=f"exp_role_{idx}")
                    exp["company"] = e2.text_input("Şirket / Kurum", value=exp.get("company", ""), key=f"exp_comp_{idx}")
                    exp["dates"] = st.text_input(
                        "Tarih Aralığı",
                        value=exp.get("dates", ""),
                        placeholder="Örn: Haz 2025 - Eyl 2025",
                        key=f"exp_date_{idx}",
                    )
                    exp["bullets"] = st.text_area(
                        "Başarılar & Görevler (Her satıra 1 madde yazın)",
                        value=exp.get("bullets", ""),
                        height=105,
                        key=f"exp_bul_{idx}",
                    )
            if st.button("➕ Yeni Deneyim Ekle", use_container_width=True):
                tpl["experience"].append({"role": "", "company": "", "dates": "", "bullets": ""})
                st.rerun()

        elif step == 4:
            st.subheader("4. Adım: Eğitim Bilgileri")
            for idx, ed in enumerate(tpl.get("education", [])):
                with st.container(border=True):
                    h1, h2 = st.columns([4, 1])
                    h1.markdown(f"**Eğitim {idx + 1}**")
                    if len(tpl["education"]) > 1 and h2.button("🗑️ Sil", key=f"del_edu_{idx}"):
                        tpl["education"].pop(idx)
                        st.rerun()
                    ed["school"] = st.text_input("Üniversite / Okul", value=ed.get("school", ""), key=f"edu_sch_{idx}")
                    ed1, ed2 = st.columns(2)
                    ed["degree"] = ed1.text_input("Bölüm / Derece", value=ed.get("degree", ""), key=f"edu_deg_{idx}")
                    ed["dates"] = ed2.text_input(
                        "Tarih Aralığı",
                        value=ed.get("dates", ""),
                        placeholder="Örn: 2024 - 2028",
                        key=f"edu_date_{idx}",
                    )
                    ed["details"] = st.text_input(
                        "Ek Not / Ortalama (opsiyonel)", value=ed.get("details", ""), key=f"edu_det_{idx}"
                    )
            if st.button("➕ Yeni Eğitim Ekle", use_container_width=True):
                tpl["education"].append({"degree": "", "school": "", "dates": "", "details": ""})
                st.rerun()

        elif step == 5:
            st.subheader("5. Adım: Projeler, Yetkinlikler & Sertifikalar")
            for idx, proj in enumerate(tpl.get("projects", [])):
                with st.container(border=True):
                    h1, h2 = st.columns([4, 1])
                    h1.markdown(f"**Proje {idx + 1}**")
                    if len(tpl["projects"]) > 1 and h2.button("🗑️ Sil", key=f"del_proj_{idx}"):
                        tpl["projects"].pop(idx)
                        st.rerun()
                    p1, p2 = st.columns(2)
                    proj["name"] = p1.text_input("Proje Adı", value=proj.get("name", ""), key=f"proj_name_{idx}")
                    proj["tech"] = p2.text_input("Kullanılan Teknolojiler", value=proj.get("tech", ""), key=f"proj_tech_{idx}")
                    proj["description"] = st.text_area(
                        "Kısa Açıklama", value=proj.get("description", ""), height=80, key=f"proj_desc_{idx}"
                    )
            if st.button("➕ Yeni Proje Ekle", use_container_width=True):
                tpl["projects"].append({"name": "", "tech": "", "description": ""})
                st.rerun()

            st.write("")
            tpl["skills"] = st.text_area(
                "🛠️ Yetkinlikler (virgülle ayırarak yazın)",
                value=tpl.get("skills", ""),
                height=90,
                placeholder="Örn: Python, SQL, Veri Analizi, Streamlit, Git, İngilizce (B1)",
            )
            tpl["certificates"] = st.text_area(
                "📜 Sertifikalar & Eğitimler (her satıra 1 adet)",
                value=tpl.get("certificates", ""),
                height=90,
            )

        elif step == 6:
            st.subheader("6. Adım: CV'niz Hazır — Şablon Seçip İndirin")
            st.success("Tüm adımları tamamladınız! Aşağıdan dilediğiniz şablonu seçip PDF olarak indirebilirsiniz.")

            new_style = st.selectbox(
                "🎨 Şablon Tasarımı",
                options=["Modern Klasik", "Minimalist Teknik", "Yönetici"],
                index=["Modern Klasik", "Minimalist Teknik", "Yönetici"].index(style),
            )
            if new_style != style:
                st.session_state["builder_style"] = new_style
                style = new_style

            st.write("")
            d1, d2 = st.columns(2)
            if d1.button("← Bilgileri Düzenlemeye Dön", use_container_width=True):
                st.session_state["builder_step"] = 2
                st.rerun()
            templated_pdf_bytes = generate_templated_cv_pdf(tpl, style)
            d2.download_button(
                label=f"📥 Profesyonel CV İndir ({style} PDF)",
                data=templated_pdf_bytes,
                file_name=f"ATS_CV_{style.replace(' ', '_')}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )

        if step < 6:
            st.write("")
            st.divider()
            nav_back, nav_next = st.columns(2)
            if step > 1:
                if nav_back.button("← Geri", use_container_width=True):
                    st.session_state["builder_step"] -= 1
                    st.rerun()
            if nav_next.button("Devam Et →", type="primary", use_container_width=True):
                st.session_state["builder_step"] += 1
                st.rerun()


# ==============================================================================
# MOD 2: MEVCUT ATS CV ANALİZ & İK DEĞERLENDİRME SAYFASI
# ==============================================================================
else:
    st.markdown(
        """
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
                        ai_result = cached_analyze_cv_with_ai(
                            cv_text=parsed["text"],
                            job_desc=job_desc,
                            seniority=seniority,
                        )

                if ai_result and ai_result["success"]:
                    ai_score = int(ai_result["data"].get("ai_score", rule_score))
                    final_score = int((rule_score * 0.70) + (ai_score * 0.30))
                    verdict = ai_result["data"].get("verdict", "Riskli")
                else:
                    final_score = rule_score
                    if final_score >= 75:
                        verdict = "Geçer"
                    elif final_score >= 50:
                        verdict = "Riskli"
                    else:
                        verdict = "Geçmez"

                # Önceki analiz varsa skorlarını karşılaştırma için sakla
                if "last_analysis" in st.session_state:
                    st.session_state["prev_analysis_scores"] = {
                        "final_score": st.session_state["last_analysis"]["final_score"],
                        "rule_score": st.session_state["last_analysis"]["rule_score"],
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

            # Önceki vs. Yeni CV Skor Karşılaştırması (Delta)
            prev_scores = st.session_state.get("prev_analysis_scores")
            final_delta = None
            rule_delta = None
            if prev_scores:
                diff_final = final_score - prev_scores["final_score"]
                diff_rule = rule_score - prev_scores["rule_score"]
                final_delta = f"{diff_final:+d} puan (Önceki: {prev_scores['final_score']})"
                rule_delta = f"{diff_rule:+d} puan (Önceki: {prev_scores['rule_score']})"

            m1, m2, m3 = st.columns(3)
            m1.metric("Genel ATS Skoru", f"{final_score} / 100", delta=final_delta)
            m2.metric("Kural Skoru", f"{rule_score} / 100", delta=rule_delta)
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

            b1, b2 = st.columns(2)
            pdf_bytes = generate_pdf_report(
                final_score=final_score,
                rule_score=rule_score,
                verdict=verdict,
                rule_result=rule_result,
                ai_result=ai_result,
            )
            b1.download_button(
                label="📥 Analiz Raporunu İndir (PDF)",
                data=pdf_bytes,
                file_name="ATS_Analiz_Raporu.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
            if b2.button(
                "✨ Bu CV'yi Sihirbazda Yeniden Oluştur →",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["app_mode"] = "builder"
                st.session_state["builder_step"] = 1
                st.rerun()

            tab1, tab2 = st.tabs([
                "✅ Kural Tabanlı Kontroller",
                "🤖 Yapay Zeka Yorumu",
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

                # İş İlanı Renkli Anahtar Kelime Rozetleri
                if has_job_desc:
                    st.markdown("#### 🏷️ İş İlanı Anahtar Kelime Eşleşmesi")
                    k = rule_result["keywords"]
                    st.write(f"**Eşleşme Oranı:** %{k['match_rate']}")
                    if k["matched"]:
                        st.markdown("**Eşleşen Anahtar Kelimeler:**")
                        st.markdown(
                            render_keyword_badges(k["matched"], "matched"),
                            unsafe_allow_html=True,
                        )
                    if k["missing"]:
                        st.markdown("**Eksik Görünebilen Anahtar Kelimeler:**")
                        st.markdown(
                            render_keyword_badges(k["missing"], "missing"),
                            unsafe_allow_html=True,
                        )

                # --- ÖLÇÜLEBİLİR ETKİ, AKSİYON FİİLLERİ & KLİŞELER ---
                impact = rule_result.get("impact", {})
                if impact:
                    st.markdown("#### 📈 Etki, Aksiyon Fiilleri & İfade Kalitesi")
                    ic1, ic2, ic3 = st.columns(3)
                    ic1.metric(
                        "Sayısal Metrik",
                        f"{impact.get('metric_count', 0)} adet",
                    )
                    ic2.metric(
                        "Aksiyon Fiili",
                        f"{impact.get('action_verb_count', 0)} adet",
                    )
                    ic3.metric(
                        "Zayıf / Klişe İfade",
                        f"{len(impact.get('weak_phrases', []))} adet",
                    )

                    if impact.get("action_verbs"):
                        st.markdown("**Tespit Edilen Güçlü Aksiyon Fiilleri:**")
                        st.markdown(
                            render_keyword_badges(
                                impact["action_verbs"], "matched"
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.info(
                            "CV'nizde 'geliştirdim, tasarladım, analiz ettim, "
                            "otomatize ettim' gibi güçlü aksiyon fiilleri "
                            "kullanmak etkinizi artırır."
                        )

                    if impact.get("weak_phrases"):
                        st.markdown(
                            "**Kaçınılması Önerilen Zayıf / Klişe İfadeler:**"
                        )
                        st.markdown(
                            render_keyword_badges(
                                impact["weak_phrases"], "missing"
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.success(
                            "Harika! CV'nizde pasif veya kanıtsız klişe ifade "
                            "tespit edilmedi."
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

                    # --- KOPYALANABİLİR HAZIR YENİ ÖZET ---
                    rewritten_sum = data.get("rewritten_summary")
                    if rewritten_sum:
                        st.markdown(
                            "#### ✍️ CV'nize Ekleyebileceğiniz Hazır Güçlü Özet"
                        )
                        st.caption(
                            "Sağ üstteki kopyalama simgesiyle doğrudan alıp "
                            "CV'nizin en üstüne yapıştırabilirsiniz:"
                        )
                        st.code(rewritten_sum, language=None)

                    # --- GÜÇLÜ YÖNLER ---
                    strengths = data.get("strengths", [])
                    if isinstance(strengths, list) and strengths:
                        st.markdown("#### 🌟 Öne Çıkan Güçlü Yönleriniz")
                        for s_item in strengths:
                            st.success(f"✓ {s_item}")

                    # --- UYGUN 3 ROL TAHMİNİ ---
                    role_matches = data.get("role_matches", [])
                    if isinstance(role_matches, list) and role_matches:
                        st.markdown("#### 🎯 CV'nize En Uygun 3 Pozisyon")
                        r_cols = st.columns(min(3, len(role_matches)))
                        for idx, rm in enumerate(role_matches[:3]):
                            with r_cols[idx]:
                                with st.container(border=True):
                                    st.markdown(f"**{rm.get('role', '')}**")
                                    pct = int(rm.get("match_percent", 0))
                                    st.progress(max(0, min(100, pct)) / 100)
                                    st.caption(
                                        f"**%{pct} uyum** — {rm.get('reason', '')}"
                                    )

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

    # ==========================================================================
    # GERÇEKÇİ MÜLAKAT SİMÜLATÖRÜ
    # ==========================================================================
    st.divider()
    st.subheader("🎤 Gerçekçi Mülakat Simülatörü")

    if "last_analysis" not in st.session_state:
        st.info(
            "Önce yukarıdan CV'nizi yükleyip analiz edin; ardından burada "
            "CV'nize ve hedef iş ilanınıza özel gerçekçi bir mülakat "
            "simülasyonu başlatabilirsiniz."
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
                st.markdown("##### ⚙️ Mülakat Ayarları")
                sc1, sc2, sc3 = st.columns(3)
                m_type = sc1.selectbox(
                    "Mülakat Türü",
                    options=[
                        "Karma (İK + Teknik)",
                        "İK / Davranışsal",
                        "Teknik / Rol Bazlı",
                    ],
                )
                m_style = sc2.selectbox(
                    "Mülakatçı Tavrı",
                    options=[
                        "Gerçekçi Kurumsal",
                        "Destekleyici İK Koçu",
                        "Zorlayıcı Teknik Lider",
                    ],
                )
                m_count = sc3.selectbox(
                    "Soru Sayısı",
                    options=[3, 5, 7],
                    index=1,
                )

                if st.button(
                    "🎬 Mülakatı Başlat",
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

                    with st.spinner("Mülakatçı odaya bağlanıyor ve ilk soruyu hazırlıyor..."):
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
                f"Soru **{shown_q} / {total_q}**"
            )
            if avg_live is not None:
                top_m.metric("Anlık Ortalama", f"{avg_live} / 100")
            if top_r.button("🔄 Yeni Mülakat", use_container_width=True):
                st.session_state["mock_active"] = False
                st.session_state["mock_finished"] = False
                st.session_state["mock_history"] = []
                st.session_state["mock_evaluations"] = []
                st.session_state["mock_q_index"] = 0
                st.session_state["mock_report"] = None
                st.rerun()

            st.progress(len(evals) / max(1, total_q))

                        # Sohbet geçmişi (mülakatçı mesajlarının altında sesli dinleme butonu)
            for idx, h in enumerate(st.session_state["mock_history"]):
                if h["role"] == "interviewer":
                    with st.chat_message("assistant"):
                        st.markdown(h["content"])
                        if st.toggle(
                            "🔊 Soruyu Sesli Dinle",
                            key=f"tts_toggle_{idx}",
                            value=(idx == len(st.session_state["mock_history"]) - 1),
                        ):
                            audio_bytes = text_to_speech_bytes(h["content"])
                            if audio_bytes:
                                st.audio(audio_bytes, format="audio/mp3")
                else:
                    with st.chat_message("user"):
                        st.markdown(h["content"])

            if evals and not st.session_state["mock_finished"]:
                last_ev = evals[-1]
                with st.expander(
                    f"📊 Son Cevap Puanı: {last_ev.get('score', 0)}/100 — Koç Notunu Gör",
                    expanded=True,
                ):
                    st.write(f"**✅ Güçlü:** {last_ev.get('strength', '')}")
                    st.write(f"**⚠️ Eksik:** {last_ev.get('missing', '')}")
                    st.caption(f"💡 **İpucu:** {last_ev.get('better_tip', '')}")

            if st.session_state["mock_active"] and not st.session_state["mock_finished"]:
                input_mode = st.radio(
                    "Cevap Verme Yöntemi:",
                    options=["✍️ Yazılı Cevap", "🎙️ Sesli Cevap (Mikrofon)"],
                    horizontal=True,
                    key="mock_input_mode",
                )

                cand_ans = ""
                submitted = False

                if input_mode == "✍️ Yazılı Cevap":
                    with st.form("mock_answer_form", clear_on_submit=True):
                        cand_ans = st.text_area(
                            "Cevabınızı yazın:",
                            height=120,
                            placeholder="Gerçek bir mülakattaymış gibi net, örnekli ve STAR formatında yanıtlayın...",
                        )
                        submitted = st.form_submit_button(
                            "📤 Cevabı Gönder", type="primary", use_container_width=True
                        )
                else:
                    st.caption(
                        "Mikrofon simgesine basıp cevabınızı konuşun, bitince "
                        "**Sesli Cevabı Gönder** butonuna tıklayın."
                    )
                    audio_val = st.audio_input(
                        "Cevabınızı kaydedin:", key=f"mock_audio_{st.session_state['mock_q_index']}"
                    )
                    if st.button(
                        "🎙️ Sesli Cevabı Metne Çevir & Gönder",
                        type="primary",
                        use_container_width=True,
                    ):
                        if audio_val is None:
                            st.warning("Lütfen önce mikrofonla bir ses kaydı alın.")
                        else:
                            with st.spinner("Sesiniz yazıya dökülüyor..."):
                                tr_res = transcribe_audio_with_gemini(
                                    audio_bytes=audio_val.getvalue(),
                                    mime_type=audio_val.type or "audio/wav",
                                )
                            if tr_res["success"]:
                                cand_ans = tr_res["text"]
                                submitted = True
                            else:
                                st.error(tr_res["error"])

                if submitted:
                    if not cand_ans.strip():
                        st.warning("Lütfen göndermeden önce bir cevap verin.")
                    else:
                        current_q_idx = st.session_state["mock_q_index"]
                        st.session_state["mock_history"].append(
                            {"role": "candidate", "content": cand_ans.strip()}
                        )
                        with st.spinner("Cevabınız değerlendiriliyor..."):
                            turn_res = run_mock_interview_turn(
                                cv_text=st.session_state.get("last_cv_text", ""),
                                job_desc=st.session_state.get("last_job_desc", ""),
                                seniority=st.session_state.get("last_seniority", "Genel"),
                                interview_type=st.session_state.get("mock_type", "Karma"),
                                interviewer_style=st.session_state.get("mock_style", "Gerçekçi Kurumsal"),
                                total_questions=total_q,
                                question_index=current_q_idx,
                                history=st.session_state["mock_history"][:-1],
                                user_answer=cand_ans.strip(),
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
                                with st.spinner("Final mülakat karneniz hazırlanıyor..."):
                                    rep_res = generate_mock_interview_report(
                                        cv_text=st.session_state.get("last_cv_text", ""),
                                        job_desc=st.session_state.get("last_job_desc", ""),
                                        seniority=st.session_state.get("last_seniority", "Genel"),
                                        interview_type=st.session_state.get("mock_type", "Karma"),
                                        evaluations=st.session_state["mock_evaluations"],
                                        history=st.session_state["mock_history"],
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
            st.markdown("### 🏆 Final Mülakat Karneniz")
            rc1, rc2 = st.columns(2)
            rc1.metric("Genel Mülakat Puanı", f"{rep.get('overall_score', 0)} / 100")
            rc2.metric("İK Kararı", rep.get("decision", "Değerlendirildi"))

            st.info(rep.get("executive_summary", ""))

            crit = rep.get("criteria", {})
            if isinstance(crit, dict) and crit:
                cc1, cc2, cc3, cc4 = st.columns(4)
                cc1.metric("İletişim", f"{crit.get('communication', 0)}")
                cc2.metric("Teknik Derinlik", f"{crit.get('technical_depth', 0)}")
                cc3.metric("STAR Yapısı", f"{crit.get('star_structure', 0)}")
                cc4.metric("Rol Uyumu", f"{crit.get('role_fit', 0)}")

            st.markdown("**🌟 Güçlü Yönleriniz**")
            for s in rep.get("top_strengths", []):
                st.write(f"- ✅ {s}")

            st.markdown("**🔧 Geliştirmeniz Gereken Alanlar**")
            for imp in rep.get("improvement_areas", []):
                st.write(f"- ⚠️ {imp}")

            if rep.get("next_prep_step"):
                st.success(f"**🎯 Bir Sonraki Adım:** {rep['next_prep_step']}")

    # ==========================================================================
    # İK'CIYA SOR SOHBET ASİSTANI
    # ==========================================================================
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
