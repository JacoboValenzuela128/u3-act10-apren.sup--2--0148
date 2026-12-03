import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

# Arath Valenzuela NC:0148

# 1. Preparación del entorno y carga de datos del Ejercicio No. 55
os.makedirs("datos-0148", exist_ok=True)

datos_reclutamiento = {
    "Candidato_ID": [f"HR-{i:03d}" for i in range(1, 13)],
    "Puntaje_Prueba_Codigo": [88, 92, 35, 42, 90, 85, 94, 89, 38, 30, 45, 40],
    "Anos_Experiencia_Tech": [4, 5, 0, 1, 4.5, 3.5, 5.5, 4, 0.5, 0, 1, 0.5],
    "Etiqueta": [1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1]
}

df = pd.DataFrame(datos_reclutamiento)
df.to_csv("datos-0148/candidatos-0148.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Descartado (0)",
    1: "Entrevista Final (1)"
}))

# 2. Preprocesamiento y escalado de características
X = df[["Puntaje_Prueba_Codigo", "Anos_Experiencia_Tech"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 3. Entrenamiento del modelo semisupervisado (Self-Training)
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

modelo_semisupervisado.fit(X_escalado, y_semi)

# 4. Predicción y análisis de resultados
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({
    0: "Descartado",
    1: "Entrevista Final"
})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())

print("\n--- TABLA COMPLETA DE CANDIDATOS CLASIFICADOS ---")
print(df[["Candidato_ID", "Puntaje_Prueba_Codigo", "Anos_Experiencia_Tech", "Etiqueta", "Estado_Final"]])

# 5. Visualización comparativa
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.scatterplot(
    data=df, x="Anos_Experiencia_Tech", y="Puntaje_Prueba_Codigo",
    hue="Etiqueta", palette={-1: "lightgray", 0: "crimson", 1: "dodgerblue"},
    s=120, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (8 Candidatos Sin Evaluar en Gris) - 0148")
axes[0].set_xlabel("Años de Experiencia Tech")
axes[0].set_ylabel("Puntaje Prueba de Código")

sns.scatterplot(
    data=df, x="Anos_Experiencia_Tech", y="Puntaje_Prueba_Codigo",
    hue="Estado_Final", palette={"Descartado": "crimson", "Entrevista Final": "dodgerblue"},
    s=120, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas) - 0148")
axes[1].set_xlabel("Años de Experiencia Tech")
axes[1].set_ylabel("Puntaje Prueba de Código")

plt.tight_layout()
plt.savefig("datos-0148/resultado-reclutamiento-0148.png", dpi=300)
plt.show()

print("\nPráctica realizada por Arath Valenzuela NC:0148.")