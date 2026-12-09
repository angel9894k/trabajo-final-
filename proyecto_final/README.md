# Nivel SNII con datos abiertos · Proyecto Final ISOF CLASS

Categoría de datos.gob.mx: **Ciencia y tecnología**
Dataset: **Investigadores del SNII-S191 (2024)**, 43,923 registros (SECIHTI/CONAHCYT).
Stack: pandas · scikit-learn · Streamlit · Groq API

## Qué hace
Clasifica el nivel SNII de un registro (Candidato/a, 1, 2, 3, Emérito/a) a partir de 9 variables:
grado, entidad, área, institución, año de ingreso, años de vigencia, tipo de apoyo, monto anual y
apoyo para ayudantes. Muestra la predicción con `predict_proba()`, un panorama nacional y recomendaciones
estratégicas y de impacto social generadas con Groq.

- Accuracy en prueba: **98.0%** (80/20 estratificado).
- Se eliminan nombres y apellidos antes de entrenar y de publicar la base reducida.
- Límite: monto, vigencia y apoyo para ayudantes dependen del nivel; es un clasificador de registros,
  no un predictor de ascensos.

## Estructura
```
app.py                       App Streamlit
entrenar.py                  Limpieza, entrenamiento y exportación del .pkl
requirements.txt
data/snii_reducido.csv       Base limpia sin nombres (la usa la app)
data/base_snii-s191_2024.csv Base original (solo local, no se sube a GitHub)
model/modelo_snii.pkl        Modelo entrenado
model/metricas.json          Métricas y matriz de confusión
.streamlit/config.toml       Tema
.streamlit/secrets.toml.example
```

## Correr en local (fuera de OneDrive)
```bash
pip install -r requirements.txt
python entrenar.py            # opcional: ya viene el .pkl
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # y pega tu llave de Groq
streamlit run app.py
```

## Subir a GitHub
```bash
git init
git add .
git commit -m "Proyecto final: clasificador SNII"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/TU_REPO.git
git push -u origin main
```
El `.gitignore` ya excluye `secrets.toml` y la base original.

## Desplegar en Streamlit Community Cloud
1. share.streamlit.io → New app → elige el repo, rama `main`, archivo `app.py`.
2. Advanced settings → Secrets, pega:
   `GROQ_API_KEY = "gsk_..."`
3. Deploy.

## Guion de exposición (4 min)
1. **Categoría y dataset (45 s):** Ciencia y tecnología; SNII-S191 2024, 43,923 investigadores.
2. **Variables y precisión (1 min):** 9 variables de entrada, objetivo = nivel SNII, 98% de accuracy;
   explica la advertencia de que monto y vigencia están ligados al nivel.
3. **Propuesta de Groq (1 min):** muestra las recomendaciones y el dato de concentración (31% en CDMX).
4. **Demo en vivo (1 min 15 s):** carga un perfil típico, cambia la entidad y genera recomendaciones.
