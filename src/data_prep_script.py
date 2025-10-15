import pandas as pd
import numpy as np
import os
from imblearn.over_sampling import SMOTE

# Rutas relativas (asumiendo que corres desde la raíz del proyecto)
raw_path = 'data/raw/'
cleaned_path = 'data/cleaned/'
os.makedirs(cleaned_path, exist_ok=True)  # Crea la carpeta si no existe

# Cargar datos principales (ajusta el nombre si tu Excel es diferente)
print("Cargando datos...")
df_data = pd.read_excel(os.path.join(raw_path, '1.BD VIANEV Niños 2021.xlsx'), sheet_name='Niños 2021')
print(f"Datos cargados: {df_data.shape[0]} filas")

# Variables relevantes (basado en tu snippet y diccionario)
relevant_cols = ['Sexo', 'Edad', 'p909FrecVerduras', 'p909FrecCarnR', 'p909FrecCarnAves', 
                 'p909FrecHuev', 'p909FrecPesc', 'p909FrecLeche', 'p909FrecMenestr', 
                 'FrecBocDulcSal', 'FrecBebAzuc', 'FrecEmbConsv', 'FrecFritura', 
                 'FrecAzucar', 'FrecFrutas', 'p403PSNiñAnemia']

# Filtrar columnas
df_clean = df_data[relevant_cols].copy()

# ===== LIMPIEZA =====
print("\n===== LIMPIEZA DE DATOS =====")

# CORRECCIÓN 1: Binarizar target correctamente (0=No anemia, 1,2,3=Sí anemia)
print("Distribución ORIGINAL de anemia:")
print(df_clean['p403PSNiñAnemia'].value_counts().sort_index())

df_clean['p403PSNiñAnemia'] = df_clean['p403PSNiñAnemia'].apply(
    lambda x: 1 if x in [1, 2, 3] else (0 if x == 0 else np.nan)
)
df_clean = df_clean.dropna(subset=['p403PSNiñAnemia'])

print("\nDistribución BINARIZADA de anemia:")
print(df_clean['p403PSNiñAnemia'].value_counts())
print(f"Porcentaje con anemia: {df_clean['p403PSNiñAnemia'].mean()*100:.2f}%")

# Reemplazar 99 con NaN (valores faltantes)
df_clean = df_clean.replace(99, np.nan)

# CORRECCIÓN 2: Parsear Edad correctamente (maneja "X Años" y números)
def parse_edad(x):
    if pd.isnull(x):
        return np.nan
    x_str = str(x).strip()
    if 'Años' in x_str or 'años' in x_str:
        try:
            return float(x_str.split()[0])
        except:
            return np.nan
    try:
        return float(x_str)
    except:
        return np.nan

df_clean['Edad'] = df_clean['Edad'].apply(parse_edad)

# Imputar NaN con mediana para columnas numéricas (incluyendo Edad)
for col in df_clean.select_dtypes(include=['number']).columns:
    if col != 'p403PSNiñAnemia':  # No imputar el target
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

# Ingeniería de features: Suma de consumos saludables
healthy_cols = ['p909FrecVerduras', 'FrecFrutas', 'p909FrecCarnR', 'p909FrecCarnAves', 
                'p909FrecHuev', 'p909FrecPesc', 'p909FrecLeche', 'p909FrecMenestr']
df_clean['ConsumoSaludable'] = df_clean[healthy_cols].sum(axis=1)

# ===== BALANCEO CON SMOTE =====
print("\n===== APLICANDO SMOTE PARA BALANCEAR CLASES =====")

# Separar features y target
X = df_clean.drop('p403PSNiñAnemia', axis=1)
y = df_clean['p403PSNiñAnemia']

# Aplicar SMOTE
smote = SMOTE(random_state=42, k_neighbors=3)  # k_neighbors bajo por clase minoritaria pequeña
X_balanced, y_balanced = smote.fit_resample(X, y)

# Crear DataFrame balanceado
df_balanced = pd.DataFrame(X_balanced, columns=X.columns)
df_balanced['p403PSNiñAnemia'] = y_balanced

print(f"\nDistribución DESPUÉS de SMOTE:")
print(df_balanced['p403PSNiñAnemia'].value_counts())
print(f"Total de filas: {len(df_balanced)}")
print(f"Porcentaje con anemia: {df_balanced['p403PSNiñAnemia'].mean()*100:.2f}%")

# ===== GUARDAR AMBOS DATASETS =====

# Guardar dataset original limpio (sin SMOTE)
original_file = os.path.join(cleaned_path, 'cleaned_vianev_data_original.csv')
df_clean.to_csv(original_file, index=False)
print(f"\n✅ Dataset ORIGINAL guardado en: {original_file}")
print(f"   Dimensiones: {df_clean.shape}")

# Guardar dataset balanceado (con SMOTE)
balanced_file = os.path.join(cleaned_path, 'cleaned_vianev_data.csv')
df_balanced.to_csv(balanced_file, index=False)
print(f"\n✅ Dataset BALANCEADO guardado en: {balanced_file}")
print(f"   Dimensiones: {df_balanced.shape}")

print("\n" + "="*60)
print("RESUMEN:")
print(f"  - Dataset original: {len(df_clean)} filas (anemia: {df_clean['p403PSNiñAnemia'].sum()})")
print(f"  - Dataset balanceado: {len(df_balanced)} filas (anemia: {df_balanced['p403PSNiñAnemia'].sum()})")
print("="*60)