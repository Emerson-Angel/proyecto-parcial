import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from ml_pipeline import DataLoader, DataPreprocessor, FeatureEngineer, ModelTrainer, ModelEvaluator, Predictor

# Cargar y preparar datos
@st.cache_resource
def load_and_train():
    loader = DataLoader()
    df = loader.load_data('data/cleaned/cleaned_vianev_data.csv')
    engineer = FeatureEngineer()
    df_engineered = engineer.engineer_features(df)
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preprocess(df_engineered)
    trainer = ModelTrainer()
    X_test, y_test, best_params = trainer.train(X, y)
    evaluator = ModelEvaluator()
    metrics, conf_matrix = evaluator.evaluate(trainer.model, X_test, y_test)
    predictor = Predictor(trainer.model, preprocessor.scaler)
    return df, predictor, metrics

df, predictor, metrics = load_and_train()

st.title('Predictor de Anemia Infantil - VIANEV 2021')

# Sidebar para input dentro de un formulario
st.sidebar.header('Ingrese Datos del Niño')
with st.sidebar.form(key='prediction_form'):
    sexo = st.selectbox('Sexo (1=Masculino, 2=Femenino)', [1, 2])
    edad = st.slider('Edad (años)', 5.0, 11.0, 8.0)
    frec_verduras = st.slider('Frecuencia Verduras (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_carn_r = st.slider('Frecuencia Carne Roja (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_carn_aves = st.slider('Frecuencia Carne Aves (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_huev = st.slider('Frecuencia Huevos (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_pesc = st.slider('Frecuencia Pescado (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_leche = st.slider('Frecuencia Leche (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_menestr = st.slider('Frecuencia Menestras (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_boc_dulc_sal = st.slider('Frecuencia Bocadillos Dulces/Salados (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_beb_azuc = st.slider('Frecuencia Bebidas Azucaradas (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_emb_consv = st.slider('Frecuencia Embutidos/Conservas (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_fritura = st.slider('Frecuencia Frituras (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_azucar = st.slider('Frecuencia Azúcar (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)
    frec_frutas = st.slider('Frecuencia Frutas (Escala: 1=Diario 2+, 6=Nunca)', 1, 6, 3)

    # Botón dentro del formulario
    submit_button = st.form_submit_button(label='Predecir')

# Crear DataFrame de input fuera del formulario
input_data = pd.DataFrame({
    'Sexo': [sexo],
    'Edad': [edad],
    'p909FrecVerduras': [frec_verduras],
    'p909FrecCarnR': [frec_carn_r],
    'p909FrecCarnAves': [frec_carn_aves],
    'p909FrecHuev': [frec_huev],
    'p909FrecPesc': [frec_pesc],
    'p909FrecLeche': [frec_leche],
    'p909FrecMenestr': [frec_menestr],
    'FrecBocDulcSal': [frec_boc_dulc_sal],
    'FrecBebAzuc': [frec_beb_azuc],
    'FrecEmbConsv': [frec_emb_consv],
    'FrecFritura': [frec_fritura],
    'FrecAzucar': [frec_azucar],
    'FrecFrutas': [frec_frutas],
    'ConsumoSaludable': [frec_verduras + frec_frutas + frec_carn_r + frec_carn_aves + frec_huev + frec_pesc + frec_leche + frec_menestr]
})

# Procesar predicción solo al hacer clic en el botón
if submit_button:
    pred, prob = predictor.predict(input_data)
    st.write(f'**Predicción:** {"Anemia" if pred[0] == 1 else "No Anemia"}')
    st.write(f'**Probabilidad de Anemia:** {prob[0]:.2%}')

# Mostrar métricas
st.header('Evaluación del Modelo')
st.write(metrics)
st.image('confusion_matrix.png')

# EDA simple
st.header('Análisis Exploratorio')
st.write(df.describe())
fig, ax = plt.subplots()
df['p403PSNiñAnemia'].value_counts().plot(kind='bar', ax=ax)
ax.set_xlabel('Anemia (0=No, 1=Sí)')
ax.set_ylabel('Frecuencia')
ax.set_title('Distribución de Anemia')
st.pyplot(fig)