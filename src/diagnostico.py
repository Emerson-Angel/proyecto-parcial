import pandas as pd

# Cargar datos limpios
df = pd.read_csv('data/cleaned/cleaned_vianev_data.csv')

print("===== DIAGNÓSTICO DEL DATASET =====")
print(f"\nTotal de filas: {len(df)}")
print(f"\nDistribución de Anemia:")
print(df['p403PSNiñAnemia'].value_counts())
print(f"\nPorcentaje con anemia: {df['p403PSNiñAnemia'].mean()*100:.2f}%")

print("\n===== ESTADÍSTICAS DE FEATURES =====")
print(df.describe())

# Ver correlación con target
print("\n===== CORRELACIÓN CON ANEMIA =====")
correlations = df.corr()['p403PSNiñAnemia'].sort_values(ascending=False)
print(correlations)