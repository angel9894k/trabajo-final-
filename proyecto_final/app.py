"""
app.py  -  Clasificador del nivel SNII (datos abiertos, datos.gob.mx)
Categoría: Ciencia y tecnología  |  Streamlit + scikit-learn + Groq API
"""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
MODELO_PKL = BASE / "model" / "modelo_snii.pkl"
METRICAS_JSON = BASE / "model" / "metricas.json"
CSV = BASE / "data" / "snii_reducido.csv"

NIVELES = {"C": "Candidato/a", "1": "Nivel 1", "2": "Nivel 2", "3": "Nivel 3", "E": "Emérito/a"}
ORDEN = ["C", "1", "2", "3", "E"]
COLORES = {"C": "#A8D5CF", "1": "#5BAAA3", "2": "#2B7F86", "3": "#1D5A73", "E": "#14344F"}
TIPO_ECON = "recibe reconocimiento y apoyo económico"
TIPO_SOLO = "recibe reconocimiento"
UMAS = "3 umas distribuidas hasta 3 ayudantes"
SIN_UMAS = "no aplica"

st.set_page_config(page_title="Nivel SNII · Datos abiertos", page_icon="🔬", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    h1 {letter-spacing: -0.02em;}
    div[data-testid="stMetric"] {background:#EEF3F4; padding:14px 16px; border-radius:10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ carga
@st.cache_resource
def cargar_modelo():
    return joblib.load(MODELO_PKL)


@st.cache_data
def cargar_datos() -> pd.DataFrame:
    return pd.read_csv(CSV, dtype={"nivel_distincion": str})


@st.cache_data
def cargar_metricas() -> dict:
    return json.loads(METRICAS_JSON.read_text(encoding="utf-8"))


modelo = cargar_modelo()
df = cargar_datos()
metricas = cargar_metricas()
N_TOTAL = len(df)


# ------------------------------------------------------------------ perfiles de ejemplo
def perfil_tipico(nivel: str) -> dict:
    sub = df[df["nivel_distincion"] == nivel]
    econ = sub[sub["tipo_apoyo"] == TIPO_ECON]
    return {
        "k_grado": sub["grado_estudios"].mode().iat[0],
        "k_entidad": sub["entidad"].mode().iat[0],
        "k_area": sub["area_conocimiento"].mode().iat[0],
        "k_inst": sub["institucion"].mode().iat[0],
        "k_anio": int(sub["anio_ingreso"].median()),
        "k_vig": float(round(sub["anios_vigencia"].median(), 1)),
        "k_tipo": TIPO_ECON,
        "k_monto": float(round(econ["monto_anual"].median(), 0)),
        "k_otros": nivel in ("3", "E"),
    }


def aplicar_perfil():
    elegido = st.session_state.get("k_preset")
    for clave, nombre in NIVELES.items():
        if nombre == elegido:
            st.session_state.update(perfil_tipico(clave))


if "k_grado" not in st.session_state:
    st.session_state.update(perfil_tipico("1"))
    st.session_state["k_preset"] = "Personalizado"

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("Perfil de la persona investigadora")
    st.selectbox(
        "Cargar un perfil típico",
        ["Personalizado"] + list(NIVELES.values()),
        key="k_preset",
        on_change=aplicar_perfil,
        help="Rellena el formulario con los valores más comunes de ese nivel.",
    )
    st.selectbox("Grado de estudios", sorted(df["grado_estudios"].unique()), key="k_grado")
    st.selectbox("Entidad de la institución", sorted(df["entidad"].unique()), key="k_entidad")
    st.selectbox("Área de conocimiento", sorted(df["area_conocimiento"].unique()), key="k_area")
    st.selectbox("Institución", sorted(df["institucion"].unique()), key="k_inst")
    st.slider("Año de ingreso a la vigencia", 1994, 2024, key="k_anio")
    st.number_input("Años de vigencia", 1.0, 110.0, step=0.5, key="k_vig")
    st.selectbox(
        "Tipo de apoyo",
        [TIPO_ECON, TIPO_SOLO],
        key="k_tipo",
        format_func=lambda t: "Reconocimiento y apoyo económico" if t == TIPO_ECON else "Solo reconocimiento",
    )
    solo_reconocimiento = st.session_state["k_tipo"] == TIPO_SOLO
    st.number_input(
        "Monto anual (MXN)", 0.0, 2_000_000.0, step=1000.0, key="k_monto", disabled=solo_reconocimiento
    )
    st.checkbox("Recibe 3 UMAs para ayudantes", key="k_otros")

# ------------------------------------------------------------------ predicción
entrada = pd.DataFrame(
    [
        {
            "grado_estudios": st.session_state["k_grado"],
            "entidad": st.session_state["k_entidad"],
            "area_conocimiento": st.session_state["k_area"],
            "institucion": st.session_state["k_inst"],
            "tipo_apoyo": st.session_state["k_tipo"],
            "otros_apoyos": UMAS if st.session_state["k_otros"] else SIN_UMAS,
            "anio_ingreso": st.session_state["k_anio"],
            "anios_vigencia": st.session_state["k_vig"],
            "monto_anual": 0.0 if solo_reconocimiento else st.session_state["k_monto"],
        }
    ]
)[metricas["features"]]

probas = modelo.predict_proba(entrada)[0]
prob_por_nivel = {c: float(p) for c, p in zip(modelo.classes_, probas)}
nivel_pred = max(prob_por_nivel, key=prob_por_nivel.get)
confianza = prob_por_nivel[nivel_pred]

# Contexto nacional para las métricas y para Groq
entidad = st.session_state["k_entidad"]
area = st.session_state["k_area"]
n_entidad = int((df["entidad"] == entidad).sum())
n_area = int((df["area_conocimiento"] == area).sum())
ranking = df["entidad"].value_counts()
pos_entidad = int(list(ranking.index).index(entidad)) + 1
pct_cdmx = float((df["entidad"] == "Ciudad de México").mean() * 100)
dist_nacional = (df["nivel_distincion"].value_counts(normalize=True) * 100).round(1).to_dict()
dist_entidad = (
    df[df["entidad"] == entidad]["nivel_distincion"].value_counts(normalize=True) * 100
).round(1).to_dict()

# ------------------------------------------------------------------ encabezado
st.title("¿En qué nivel del SNII está este perfil?")
st.caption(
    "Clasificador entrenado con las bases abiertas del Sistema Nacional de Investigadoras e Investigadores "
    f"(S191, 2024) · {N_TOTAL:,} registros · datos.gob.mx, categoría Ciencia y tecnología"
)

tab_pred, tab_pais, tab_modelo = st.tabs(["Predicción y recomendaciones", "Panorama nacional", "Sobre el modelo"])

# ------------------------------------------------------------------ pestaña 1
with tab_pred:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nivel estimado", NIVELES[nivel_pred])
    c2.metric("Confianza del modelo", f"{confianza:.1%}")
    c3.metric(f"Investigadores en {entidad}", f"{n_entidad:,}", f"lugar {pos_entidad} de {len(ranking)}", delta_color="off")
    c4.metric("Concentración en CDMX", f"{pct_cdmx:.1f}%", help="Porcentaje del SNII en instituciones de la Ciudad de México.")

    izq, der = st.columns([3, 2])
    with izq:
        st.subheader("Probabilidad por nivel")
        tabla = pd.DataFrame({"Nivel": [NIVELES[c] for c in ORDEN if c in prob_por_nivel],
                              "Probabilidad": [prob_por_nivel[c] for c in ORDEN if c in prob_por_nivel],
                              "clave": [c for c in ORDEN if c in prob_por_nivel]})
        fig = px.bar(tabla, x="Probabilidad", y="Nivel", orientation="h", color="clave",
                     color_discrete_map=COLORES, text=tabla["Probabilidad"].map("{:.1%}".format))
        fig.update_layout(showlegend=False, height=300, margin=dict(l=0, r=10, t=10, b=0),
                          xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis=dict(autorange="reversed", title=None))
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig, width="stretch")
    with der:
        st.subheader(f"Niveles en {entidad}")
        comp = pd.DataFrame({
            "Nivel": [NIVELES[c] for c in ORDEN],
            "Entidad": [dist_entidad.get(c, 0.0) for c in ORDEN],
            "Nacional": [dist_nacional.get(c, 0.0) for c in ORDEN],
        })
        fig2 = go.Figure()
        fig2.add_bar(x=comp["Nivel"], y=comp["Entidad"], name=entidad, marker_color="#1D5A73")
        fig2.add_bar(x=comp["Nivel"], y=comp["Nacional"], name="Nacional", marker_color="#A8D5CF")
        fig2.update_layout(barmode="group", height=300, margin=dict(l=0, r=0, t=10, b=0),
                           yaxis_title="% de investigadores", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig2, width="stretch")

    st.divider()
    st.subheader("Recomendaciones estratégicas con IA (Groq)")
    st.write(
        "La IA recibe el perfil, el nivel estimado y el contexto nacional de la base, "
        "y propone acciones para la persona, su institución y la política científica."
    )

    def obtener_llave() -> str:
        try:
            llave = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            llave = ""
        return llave or os.environ.get("GROQ_API_KEY", "")

    llave = obtener_llave()
    if not llave:
        llave = st.text_input("Llave de Groq API", type="password",
                              help="En la nube se guarda en st.secrets; aquí puedes pegarla solo para probar.")

    SISTEMA = (
        "Eres un asesor de política científica y carrera académica en México. Respondes en español, "
        "con claridad y sin inventar cifras: usa solo los datos del contexto. Sé concreto y breve."
    )

    def construir_prompt() -> str:
        contexto = {
            "perfil": {
                "grado": st.session_state["k_grado"], "entidad": entidad, "area": area,
                "institucion": st.session_state["k_inst"], "anio_ingreso": st.session_state["k_anio"],
                "anios_vigencia": st.session_state["k_vig"], "tipo_apoyo": st.session_state["k_tipo"],
                "monto_anual_mxn": float(entrada["monto_anual"].iat[0]),
            },
            "prediccion": {"nivel": NIVELES[nivel_pred], "confianza_pct": round(confianza * 100, 1),
                           "probabilidades_pct": {NIVELES[c]: round(p * 100, 1) for c, p in prob_por_nivel.items()}},
            "contexto_nacional": {
                "total_investigadores": N_TOTAL,
                "investigadores_en_la_entidad": n_entidad,
                "lugar_de_la_entidad_por_numero_de_investigadores": f"{pos_entidad} de {len(ranking)}",
                "porcentaje_en_cdmx": round(pct_cdmx, 1),
                "investigadores_en_el_area": n_area,
                "porcentaje_area_nacional": round(n_area / N_TOTAL * 100, 1),
                "distribucion_nivel_entidad_pct": {NIVELES[c]: v for c, v in dist_entidad.items()},
                "distribucion_nivel_nacional_pct": {NIVELES[c]: v for c, v in dist_nacional.items()},
            },
        }
        return (
            "Con base en este contexto (JSON):\n"
            f"{json.dumps(contexto, ensure_ascii=False, indent=2)}\n\n"
            "Entrega, en máximo 250 palabras y con estos encabezados:\n"
            "1. Lectura del perfil (2 frases).\n"
            "2. Tres recomendaciones estratégicas para avanzar o consolidarse en el SNII.\n"
            "3. Dos acciones de impacto social o política pública (descentralización, "
            "equidad entre regiones y áreas del conocimiento) basadas en los datos.\n"
            "4. Una advertencia sobre los límites del modelo."
        )

    def modelos_candidatos(cliente) -> list[str]:
        """Detecta dinámicamente los modelos de chat activos en la cuenta de Groq."""
        activos = []
        for m in cliente.models.list().data:
            if getattr(m, "active", True) is False:
                continue
            mid = m.id
            if any(x in mid.lower() for x in ("whisper", "guard", "tts", "orpheus", "playai", "embed")):
                continue
            activos.append(mid)
        preferidos = ("llama-3.3-70b", "gpt-oss-120b", "llama-4", "qwen", "gpt-oss-20b", "llama-3.1-8b")
        def prioridad(mid: str) -> int:
            for i, p in enumerate(preferidos):
                if p in mid.lower():
                    return i
            return len(preferidos)
        return sorted(activos, key=prioridad)

    def consultar_groq(api_key: str) -> tuple[str, str]:
        from groq import Groq
        cliente = Groq(api_key=api_key)
        errores = []
        for mid in modelos_candidatos(cliente):
            try:
                resp = cliente.chat.completions.create(
                    model=mid, temperature=0.4, max_tokens=700,
                    messages=[{"role": "system", "content": SISTEMA},
                              {"role": "user", "content": construir_prompt()}],
                )
                return resp.choices[0].message.content, mid
            except Exception as e:  # prueba el siguiente modelo activo
                errores.append(f"{mid}: {e}")
        raise RuntimeError("Ningún modelo de Groq respondió. " + " | ".join(errores[:2]))

    if st.button("Generar recomendaciones", type="primary", disabled=not llave):
        with st.spinner("Consultando Groq..."):
            try:
                texto, usado = consultar_groq(llave)
                st.session_state["groq_texto"] = (texto, usado)
            except Exception as e:
                st.session_state.pop("groq_texto", None)
                st.error(f"No se pudo generar la respuesta: {e}")
    if "groq_texto" in st.session_state:
        texto, usado = st.session_state["groq_texto"]
        st.markdown(texto)
        st.caption(f"Generado con {usado} (modelo activo detectado en tu cuenta de Groq). "
                   "La respuesta corresponde al perfil de la última generación.")

# ------------------------------------------------------------------ pestaña 2
with tab_pais:
    st.subheader("Dónde están las personas investigadoras")
    a, b = st.columns(2)
    with a:
        top = ranking.head(15).rename_axis("Entidad").reset_index(name="Investigadores")
        top["sel"] = top["Entidad"].eq(entidad)
        figp = px.bar(top, x="Investigadores", y="Entidad", orientation="h", color="sel",
                      color_discrete_map={True: "#14344F", False: "#A8D5CF"})
        figp.update_layout(showlegend=False, height=470, margin=dict(l=0, r=0, t=30, b=0),
                           title="15 entidades con más investigadores", yaxis=dict(autorange="reversed", title=None))
        st.plotly_chart(figp, width="stretch")
    with b:
        cruce = pd.crosstab(df["area_conocimiento"], df["nivel_distincion"])[ORDEN]
        cruce = cruce.loc[cruce.sum(axis=1).sort_values().index]
        figa = go.Figure()
        for c in ORDEN:
            figa.add_bar(y=cruce.index, x=cruce[c], name=NIVELES[c], orientation="h", marker_color=COLORES[c])
        figa.update_layout(barmode="stack", height=470, margin=dict(l=0, r=0, t=30, b=0),
                           title="Niveles por área del conocimiento", legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(figa, width="stretch")

    st.subheader("Monto anual por nivel")
    econ = df[(df["tipo_apoyo"] == TIPO_ECON) & (df["monto_anual"] > 0)].copy()
    econ["Nivel"] = econ["nivel_distincion"].map(NIVELES)
    figb = px.box(econ, x="Nivel", y="monto_anual", color="nivel_distincion", color_discrete_map=COLORES,
                  category_orders={"Nivel": [NIVELES[c] for c in ORDEN]})
    figb.update_layout(showlegend=False, height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="MXN al año")
    st.plotly_chart(figb, width="stretch")

# ------------------------------------------------------------------ pestaña 3
with tab_modelo:
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy en prueba", f"{metricas['accuracy']:.1%}")
    m2.metric("Registros de entrenamiento", f"{metricas['n_entrenamiento']:,}")
    m3.metric("Registros de prueba", f"{metricas['n_prueba']:,}")

    cm = pd.DataFrame(metricas["matriz_confusion"], index=[NIVELES[c] for c in metricas["clases"]],
                      columns=[NIVELES[c] for c in metricas["clases"]])
    figc = px.imshow(cm, text_auto=True, color_continuous_scale=["#EEF3F4", "#1D5A73"],
                     labels=dict(x="Predicho", y="Real"))
    figc.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
    st.plotly_chart(figc, width="stretch")

    st.subheader("Cómo se construyó")
    st.markdown(
        """
        - **Datos:** base abierta *Investigadores del SNII-S191 (2024)*, datos.gob.mx, 43,923 registros.
          Se eliminaron nombres y apellidos antes de entrenar.
        - **Variable objetivo:** nivel SNII (Candidato/a, 1, 2, 3 y Emérito/a).
        - **Variables de entrada (9):** grado de estudios, entidad, área, institución, año de ingreso,
          años de vigencia, tipo de apoyo, monto anual y apoyo para ayudantes.
        - **Modelo:** Gradient Boosting (scikit-learn), 80% entrenamiento / 20% prueba estratificada.
        """
    )
    st.info(
        "**Límite importante:** el monto anual, la vigencia y el apoyo para ayudantes están definidos por el "
        "propio nivel SNII, por eso el modelo acierta tanto. Úsalo como clasificador de registros "
        "y como herramienta de análisis, no como predictor de quién ascenderá de nivel."
    )
