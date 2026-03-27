# ============================================================
#  PREDICTOR DE INMUEBLES EN EDIFICIO — PANAMÁ
#  Interfaz Web con Streamlit
#  Grupo 8 — INCAE 2026
#
#  USO LOCAL:  streamlit run app.py
#  DEPLOY:     Streamlit Cloud → github.com/tu-repo
#
#  ARCHIVOS NECESARIOS EN LA MISMA CARPETA:
#  - lgbm_modelo_nativo.txt
#  - encodings_inmuebles.pkl
# ============================================================

import os
import streamlit as st
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

# ── Configuración de página ───────────────────────────────────
st.set_page_config(
    page_title="Predictor Inmuebles Panamá",
    page_icon="🏢",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── CSS personalizado ─────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
  }

  /* Fondo general */
  .stApp {
    background: linear-gradient(135deg, #0D1B2A 0%, #1F3A5F 50%, #0D1B2A 100%);
    min-height: 100vh;
  }

  /* Tarjeta principal */
  .main-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(0,180,216,0.25);
    border-radius: 20px;
    padding: 2.5rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(10px);
  }

  /* Título principal */
  .hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    color: #FFFFFF;
    line-height: 1.2;
    margin: 0;
    padding: 0;
  }

  .hero-title span {
    color: #00B4D8;
  }

  .hero-subtitle {
    font-size: 0.95rem;
    color: #94A3B8;
    margin-top: 0.4rem;
    font-weight: 300;
    letter-spacing: 0.5px;
  }

  /* Chips de métricas */
  .metric-chips {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin: 1.2rem 0;
  }

  .chip {
    background: rgba(0,180,216,0.15);
    border: 1px solid rgba(0,180,216,0.4);
    border-radius: 50px;
    padding: 4px 14px;
    font-size: 0.78rem;
    color: #00B4D8;
    font-weight: 500;
    letter-spacing: 0.3px;
  }

  /* Labels de inputs */
  label, .stSelectbox label, .stSlider label, .stNumberInput label {
    color: #CBD5E1 !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.3px;
  }

  /* Selectbox estilo */
  .stSelectbox > div > div {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(0,180,216,0.3) !important;
    border-radius: 10px !important;
    color: white !important;
  }

  /* Number input */
  .stNumberInput > div > div > input {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(0,180,216,0.3) !important;
    border-radius: 10px !important;
    color: white !important;
  }

  /* Slider */
  .stSlider > div > div > div > div {
    background: #00B4D8 !important;
  }

  /* Botón principal */
  .stButton > button {
    background: linear-gradient(135deg, #00B4D8, #0077B6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    font-family: 'DM Sans', sans-serif !important;
    width: 100% !important;
    letter-spacing: 0.5px;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 20px rgba(0,180,216,0.3) !important;
  }

  .stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 25px rgba(0,180,216,0.45) !important;
  }

  /* Resultado card */
  .result-card {
    background: linear-gradient(135deg, rgba(0,180,216,0.12), rgba(0,119,182,0.08));
    border: 1px solid rgba(0,180,216,0.5);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1.5rem 0;
  }

  .result-label {
    font-size: 0.85rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.5rem;
  }

  .result-value {
    font-family: 'DM Serif Display', serif;
    font-size: 3.2rem;
    color: #00B4D8;
    line-height: 1;
    margin: 0.3rem 0;
  }

  .result-note {
    font-size: 0.8rem;
    color: #64748B;
    margin-top: 0.5rem;
  }

  /* Tabla de transformaciones */
  .transform-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    font-size: 0.85rem;
  }

  .transform-label { color: #94A3B8; }
  .transform-value { color: #E2E8F0; font-weight: 500; }

  /* Sección de historial */
  .hist-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.3rem;
    color: #FFFFFF;
    margin-bottom: 0.8rem;
  }

  /* Advertencia */
  .warning-box {
    background: rgba(245,158,11,0.1);
    border: 1px solid rgba(245,158,11,0.3);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.82rem;
    color: #FCD34D;
    margin-top: 0.8rem;
  }

  /* Footer */
  .footer-text {
    text-align: center;
    font-size: 0.75rem;
    color: #475569;
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid rgba(255,255,255,0.06);
  }

  /* Quitar fondo blanco de Streamlit */
  .block-container {
    padding-top: 2rem !important;
    max-width: 750px !important;
  }

  /* Ocultar menú y footer de Streamlit */
  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
  header {visibility: hidden;}

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: transparent;
  }

  .stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.05);
    border-radius: 10px;
    color: #94A3B8;
    border: 1px solid rgba(255,255,255,0.08);
    padding: 8px 20px;
  }

  .stTabs [aria-selected="true"] {
    background: rgba(0,180,216,0.15) !important;
    border-color: rgba(0,180,216,0.4) !important;
    color: #00B4D8 !important;
  }

  div[data-testid="stDataFrame"] {
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    overflow: hidden;
  }
</style>
""", unsafe_allow_html=True)


# ── Cargar modelo y encodings (con caché) ─────────────────────
@st.cache_resource
def cargar_modelo():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    modelo    = lgb.Booster(model_file=os.path.join(BASE_DIR, 'lgbm_modelo_nativo.txt'))
    encodings = joblib.load(os.path.join(BASE_DIR, 'encodings_inmuebles.pkl'))
    return modelo, encodings

modelo, encodings = cargar_modelo()

# Ordenar provincias por rank para el selectbox
provincias_ordenadas = sorted(
    encodings['prov_rank'].items(), key=lambda x: x[1]
)
lista_provincias = [p[0] for p in provincias_ordenadas]

# Ordenar distritos por rank
distritos_ordenados = sorted(
    encodings['dist_rank'].items(), key=lambda x: x[1]
)
lista_distritos = [d[0] for d in distritos_ordenados]


# ── Función de predicción ─────────────────────────────────────
def predecir(superficie_m2, valor_m2, provincia, distrito):
    wl = encodings['wins_limits']
    sup_w = np.clip(superficie_m2,
                    wl['superficie_inicial_m2']['p01'],
                    wl['superficie_inicial_m2']['p99'])
    vm2_w = np.clip(valor_m2,
                    wl['valor_m2']['p01'],
                    wl['valor_m2']['p99'])
    log_sup = np.log1p(sup_w)
    log_vm2 = np.log1p(vm2_w)
    prov_rank = encodings['prov_rank'].get(provincia, 6)
    dist_rank = encodings['dist_rank'].get(distrito, 15)

    entrada = pd.DataFrame([{
        'superficie_inicial_m2_w'    : sup_w,
        'valor_m2_w'                 : vm2_w,
        'log_superficie_inicial_m2_w': log_sup,
        'log_valor_m2_w'             : log_vm2,
        'provincia_rank'             : prov_rank,
        'distrito_rank'              : dist_rank
    }])
    entrada = entrada[encodings['columnas_X']]
    pred_log = modelo.predict(entrada.values)[0]
    pred_usd = np.expm1(pred_log)

    return {
        'sup_w'      : round(sup_w, 2),
        'vm2_w'      : round(vm2_w, 2),
        'log_sup'    : round(log_sup, 4),
        'log_vm2'    : round(log_vm2, 4),
        'prov_rank'  : prov_rank,
        'dist_rank'  : dist_rank,
        'pred_log'   : round(float(pred_log), 4),
        'pred_usd'   : round(pred_usd, 2),
        'pred_fmt'   : f"${pred_usd:,.2f}"
    }


# ── Inicializar historial en session state ────────────────────
if 'historial' not in st.session_state:
    st.session_state.historial = []


# ══════════════════════════════════════════════════════════════
# INTERFAZ PRINCIPAL
# ══════════════════════════════════════════════════════════════

# ── HEADER ───────────────────────────────────────────────────
st.markdown("""
<div class="main-card">
  <h1 class="hero-title">Predictor de Valor<br><span>Inmuebles en Edificios</span></h1>
  <p class="hero-subtitle">República de Panamá · Modelo LightGBM · Grupo 8 INCAE 2026</p>
  <div class="metric-chips">
    <span class="chip">R² = 0.965</span>
    <span class="chip">7,874 propiedades</span>
    <span class="chip">9 provincias</span>
    <span class="chip">Solo edificios</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── TABS ─────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🏢 Nueva Predicción", "📋 Historial", "ℹ️ Información"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — NUEVA PREDICCIÓN
# ══════════════════════════════════════════════════════════════
with tab1:

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Nombre del cliente ────────────────────────────────────
    nombre_cliente = st.text_input(
        "Nombre del cliente (opcional)",
        placeholder="Ej: Juan Pérez",
        key="nombre"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Dos columnas: superficie y valor/m² ──────────────────
    col1, col2 = st.columns(2)

    with col1:
        superficie = st.number_input(
            "Superficie en m²",
            min_value=1.0,
            max_value=1195.0,
            value=120.0,
            step=5.0,
            help="Superficie del inmueble. Rango válido: 31 – 1,196 m²"
        )

    with col2:
        valor_m2 = st.number_input(
            "Precio por m² (USD)",
            min_value=32.0,
            max_value=4793.0,
            value=1800.0,
            step=50.0,
            help="Precio de mercado por metro cuadrado. Rango: $33 – $4,793"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Dos columnas: provincia y distrito ───────────────────
    col3, col4 = st.columns(2)

    with col3:
        provincia = st.selectbox(
            "Provincia",
            options=lista_provincias,
            index=lista_provincias.index('Panamá'),
            help="Selecciona la provincia donde se ubica el inmueble"
        )

    with col4:
        distrito = st.selectbox(
            "Distrito",
            options=lista_distritos,
            index=0,
            help="Selecciona el distrito. Si no aparece el exacto, elige el más cercano."
        )

    # ── Valor estimado preview ────────────────────────────────
    valor_total_est = superficie * valor_m2
    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.04);
        border-radius: 10px;
        padding: 0.7rem 1rem;
        margin: 0.8rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
    ">
        <span style="color: #64748B; font-size: 0.83rem;">Valor referencial (sup × precio/m²)</span>
        <span style="color: #94A3B8; font-weight: 600;">${valor_total_est:,.0f}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Botón de predicción ───────────────────────────────────
    if st.button("🔮 Calcular Valor del Inmueble"):

        with st.spinner("Calculando..."):
            r = predecir(superficie, valor_m2, provincia, distrito)

        # Resultado principal
        nombre_display = nombre_cliente if nombre_cliente else "Inmueble"
        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Valor estimado de traspaso</div>
            <div class="result-value">{r['pred_fmt']}</div>
            <div style="color: #94A3B8; font-size: 0.9rem; margin-top: 0.5rem;">
                {nombre_display} · {superficie} m² en {provincia}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Transformaciones aplicadas (expandible)
        with st.expander("📊 Ver transformaciones aplicadas"):
            st.markdown(f"""
            <div class="transform-row">
                <span class="transform-label">Superficie ingresada</span>
                <span class="transform-value">{superficie} m²</span>
            </div>
            <div class="transform-row">
                <span class="transform-label">Superficie winsorizada (p1-p99)</span>
                <span class="transform-value">{r['sup_w']} m²</span>
            </div>
            <div class="transform-row">
                <span class="transform-label">log1p(superficie)</span>
                <span class="transform-value">{r['log_sup']}</span>
            </div>
            <div class="transform-row">
                <span class="transform-label">Valor/m² ingresado</span>
                <span class="transform-value">${valor_m2:,.2f}</span>
            </div>
            <div class="transform-row">
                <span class="transform-label">Valor/m² winsorizado (p1-p99)</span>
                <span class="transform-value">${r['vm2_w']:,.2f}</span>
            </div>
            <div class="transform-row">
                <span class="transform-label">log1p(valor/m²)</span>
                <span class="transform-value">{r['log_vm2']}</span>
            </div>
            <div class="transform-row">
                <span class="transform-label">Provincia rank</span>
                <span class="transform-value">{provincia} → {r['prov_rank']}</span>
            </div>
            <div class="transform-row">
                <span class="transform-label">Distrito rank</span>
                <span class="transform-value">{distrito} → {r['dist_rank']}</span>
            </div>
            <div class="transform-row">
                <span class="transform-label">Predicción escala log</span>
                <span class="transform-value">{r['pred_log']}</span>
            </div>
            <div class="transform-row" style="border-bottom: none;">
                <span class="transform-label">expm1(pred_log) → USD</span>
                <span class="transform-value" style="color: #00B4D8;">{r['pred_fmt']}</span>
            </div>
            """, unsafe_allow_html=True)

        # Aviso de limitaciones
        st.markdown("""
        <div class="warning-box">
            ⚠️ Modelo entrenado exclusivamente con propiedades en edificio en Panamá.
            No aplica para terrenos, casas ni propiedades rurales.
        </div>
        """, unsafe_allow_html=True)

        # Guardar en historial
        st.session_state.historial.append({
            'Cliente'    : nombre_display,
            'Provincia'  : provincia,
            'Distrito'   : distrito,
            'Superficie' : f"{superficie} m²",
            'Precio/m²'  : f"${valor_m2:,.0f}",
            'Predicción' : r['pred_fmt']
        })

        st.success(f"✅ Predicción guardada en historial ({len(st.session_state.historial)} total)")


# ══════════════════════════════════════════════════════════════
# TAB 2 — HISTORIAL
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<br>", unsafe_allow_html=True)

    if not st.session_state.historial:
        st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #475569;">
            <div style="font-size: 2.5rem; margin-bottom: 1rem;">📋</div>
            <div style="font-size: 1rem;">Aún no hay predicciones en esta sesión.</div>
            <div style="font-size: 0.85rem; margin-top: 0.4rem;">
                Ve a <strong>Nueva Predicción</strong> para comenzar.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
            <span style="color: #E2E8F0; font-size: 1rem; font-weight: 600;">
                {len(st.session_state.historial)} predicción(es) en esta sesión
            </span>
        </div>
        """, unsafe_allow_html=True)

        df_hist = pd.DataFrame(st.session_state.historial)
        st.dataframe(
            df_hist,
            use_container_width=True,
            hide_index=True
        )

        # Botón de descarga CSV
        csv = df_hist.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Descargar historial en CSV",
            data=csv,
            file_name="historial_predicciones.csv",
            mime="text/csv"
        )

        # Botón limpiar historial
        if st.button("🗑️ Limpiar historial"):
            st.session_state.historial = []
            st.rerun()


# ══════════════════════════════════════════════════════════════
# TAB 3 — INFORMACIÓN
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("""
        **📊 Métricas del modelo**
        - R² = **0.965** en test set
        - RMSE = 0.177 (escala log)
        - CV promedio = 0.9557 ± 0.0165
        - Algoritmo: **LightGBM**
        """)

        st.markdown("""
        **🗺️ Cobertura geográfica**
        - 9 provincias de Panamá
        - 29 distritos representados
        - 7,874 propiedades en edificio
        """)

    with col_b:
        st.markdown("""
        **⚙️ Pipeline de transformaciones**
        1. Winsorización p1-p99
        2. Transformación log1p
        3. Encoding ordinal por precio mediano
        4. Predicción LightGBM
        5. Inversión expm1 → USD
        """)

        st.markdown("""
        **⚠️ Limitaciones**
        - Solo válido para **edificios**
        - No aplica a terrenos ni casas
        - Rango superficie: 31 – 1,196 m²
        - Rango precio/m²: $33 – $4,793
        """)

    st.markdown("---")

    st.markdown("""
    **📌 Provincias disponibles con ranking de mercado**
    """)

    prov_data = [{
        'Provincia': prov,
        'Rank de mercado': rank,
        'Posición': '🟢 Más económica' if rank <= 3 else ('🟡 Media' if rank <= 6 else '🔴 Más cara')
    } for prov, rank in sorted(encodings['prov_rank'].items(), key=lambda x: x[1])]

    st.dataframe(
        pd.DataFrame(prov_data),
        use_container_width=True,
        hide_index=True
    )


# ── FOOTER ───────────────────────────────────────────────────
st.markdown("""
<div class="footer-text">
    Grupo 8 · INCAE Business School · Inteligencia Artificial: Fundamentos e Implementación · 2026<br>
    Annette Planells · Diego Gordón · Vladimir González · Andrés Carrera · Rafael Vega · Laura Pedraza
</div>
""", unsafe_allow_html=True)
