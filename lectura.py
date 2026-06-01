# ============================================================
# MODELO DE ÁRBOL DE DECISIÓN
# Predicción de dificultades lectoras en niños
# Dataset: Dyslexia - Luzrello (Kaggle)
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
from sklearn.preprocessing import LabelEncoder

# ============================================================
# PASO 1: CARGA Y COMBINA LOS DOS ARCHIVOS
# ============================================================

df_desktop = pd.read_csv("Dyslexia_data/Dyt-desktop.csv", sep=";")
df_tablet  = pd.read_csv("Dyslexia_data/Dyt-tablet.csv",  sep=";")

# Unimos los dos datasets en uno solo
df = pd.concat([df_desktop, df_tablet], ignore_index=True)

print("=" * 50)
print("PASO 1 — Dataset cargado")
print(f"  Filas totales : {df.shape[0]}")
print(f"  Columnas      : {df.shape[1]}")
print(f"  Con dislexia  : {df['Dyslexia'].value_counts()['Yes']}")
print(f"  Sin dislexia  : {df['Dyslexia'].value_counts()['No']}")
print("=" * 50)

# ============================================================
# PASO 2: LIMPIA LOS DATOS
# ============================================================

# Eliminar filas con valores nulos
df = df.dropna()

# Convierte columnas de texto a números (Gender, Nativelang, etc.)
le = LabelEncoder()
for col in ["Gender", "Nativelang", "Otherlang"]:
    df[col] = le.fit_transform(df[col])

# Convierte el target: Yes=1, No=0
df["Dyslexia"] = df["Dyslexia"].map({"Yes": 1, "No": 0})

print("\nPASO 2 — Datos limpios")
print(f"  Filas después de limpiar: {df.shape[0]}")
print(f"  Sin dislexia  : {(df['Dyslexia'] == 0).sum()}")
print(f"  Con dislexia  : {(df['Dyslexia'] == 1).sum()}")
print("=" * 50)

# PASO 3: FEATURES Y TARGET
# tomo el promedio de accuracy, missrate y hits por alumno
# descarte Gender y Nativelang porque no aportaban en las pruebas iniciales

accuracy_cols = [col for col in df.columns if col.startswith("Accuracy")]
missrate_cols = [col for col in df.columns if col.startswith("Missrate")]
hits_cols     = [col for col in df.columns if col.startswith("Hits")]

# Creamos features resumidas (promedios por alumno)
df["accuracy_promedio"] = df[accuracy_cols].mean(axis=1)
df["missrate_promedio"]  = df[missrate_cols].mean(axis=1)
df["hits_promedio"]      = df[hits_cols].mean(axis=1)
print("missrate rango:", round(df["missrate_promedio"].min(),2), "–", round(df["missrate_promedio"].max(),2))
print("hits rango:    ", round(df["hits_promedio"].min(),2),     "–", round(df["hits_promedio"].max(),2))

# Correlación entre features candidatas y variable objetivo
correlaciones = df[["accuracy_promedio", "missrate_promedio", "hits_promedio", "Age", "Dyslexia"]].corr()["Dyslexia"].drop("Dyslexia")
print("\nCorrelación de Pearson con Dyslexia:")
print(correlaciones.round(3))

from sklearn.feature_selection import mutual_info_classif
mi = mutual_info_classif(df[["Age", "missrate_promedio", "hits_promedio", "accuracy_promedio"]], df["Dyslexia"], random_state=42)
print("\nInformación mutua con Dyslexia:")
for feat, val in zip(["Age", "missrate_promedio", "hits_promedio", "accuracy_promedio"], mi):
    print(f"  {feat}: {val:.4f}")

# Features que usará el modelo
features = ["Age", "missrate_promedio", "hits_promedio"]
X = df[features]
y = df["Dyslexia"]

print("\nPASO 3 — Features seleccionadas:")
for f in features:
    print(f"  - {f}")
print("=" * 50)

# ============================================================
# PASO 4: DIVIDE EN ENTRENAMIENTO Y PRUEBA (80% / 20%)
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nPASO 4 — División de datos")
print(f"  Entrenamiento : {X_train.shape[0]} alumnos")
print(f"  Prueba        : {X_test.shape[0]} alumnos")
print("=" * 50)

# ============================================================
# PASO 5: ENTRENA EL ÁRBOL DE DECISIÓN
# ============================================================

modelo = DecisionTreeClassifier(
    max_depth=4,        # Limito la profundidad para evitar sobreajuste
    random_state=42
)

modelo.fit(X_train, y_train)

# ── Modelo BALANCEADO (corrección de desbalance) ──
modelo_balanceado = DecisionTreeClassifier(
    max_depth=4,
    random_state=42,
    class_weight='balanced'   
)
modelo_balanceado.fit(X_train, y_train)

print("\nPASO 5 — Modelo entrenado ✓")
print("=" * 50)

# ── Modelo SMOTE ──
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
modelo_smote = DecisionTreeClassifier(max_depth=4, random_state=42)
modelo_smote.fit(X_train_sm, y_train_sm)
print(f"SMOTE — negativos en entrenamiento: {(y_train_sm == 0).sum()}")
print(f"SMOTE — positivos totales:          {(y_train_sm == 1).sum()}")
print(f"SMOTE — positivos sintéticos:       {(y_train_sm == 1).sum() - (y_train == 1).sum()}")

# ============================================================
# PASO 6: EVALUA EL MODELO
# ============================================================

y_pred = modelo.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm       = confusion_matrix(y_test, y_pred)
reporte  = classification_report(y_test, y_pred,
                                  target_names=["Sin dislexia", "Con dislexia"])

print(f"\nPASO 6 — Resultados del modelo")
print(f"  Accuracy (precisión general): {accuracy:.2%}")
print()
print("Reporte completo:")
print(reporte)
print("=" * 50)

# ── Evaluación modelo balanceado ──
y_pred_bal = modelo_balanceado.predict(X_test)

print("\nPASO 6B — Resultados modelo CON corrección de desbalance")
print(classification_report(y_test, y_pred_bal,
                             target_names=["Sin dislexia", "Con dislexia"]))

acc_bal_exacta = accuracy_score(y_test, y_pred_bal)
print(f"  Exactitud exacta modelo balanceado: {acc_bal_exacta:.4f}  →  {acc_bal_exacta:.2%}")

y_pred_sm = modelo_smote.predict(X_test)
print("\nPASO 6C — Resultados modelo CON SMOTE")
print(classification_report(y_test, y_pred_sm,
                             target_names=["Sin dislexia", "Con dislexia"]))

# ============================================================
# PASO 7: VISUALIZACIONES
# ============================================================

# --- Gráfico 1: Matrices de confusión + comparación de métricas ---
import numpy as np
from sklearn.metrics import classification_report as cr

cm_base = confusion_matrix(y_test, y_pred)
cm_bal  = confusion_matrix(y_test, y_pred_bal)

rep_base = cr(y_test, y_pred,     output_dict=True)
rep_bal  = cr(y_test, y_pred_bal, output_dict=True)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

sns.heatmap(cm_base, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["Sin dislexia", "Con dislexia"],
            yticklabels=["Sin dislexia", "Con dislexia"])
axes[0].set_title("Matriz de Confusión\nSin corrección", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Valor Real")
axes[0].set_xlabel("Predicción")

sns.heatmap(cm_bal, annot=True, fmt="d", cmap="Greens", ax=axes[1],
            xticklabels=["Sin dislexia", "Con dislexia"],
            yticklabels=["Sin dislexia", "Con dislexia"])
axes[1].set_title("Matriz de Confusión\nCon class_weight='balanced'", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Valor Real")
axes[1].set_xlabel("Predicción")

metricas = ["Exactitud", "Precisión\n(dislexia)", "Recall\n(dislexia)", "F1\n(dislexia)"]
vals_base = [rep_base['accuracy'], rep_base['1']['precision'],
             rep_base['1']['recall'], rep_base['1']['f1-score']]
vals_bal  = [rep_bal['accuracy'],  rep_bal['1']['precision'],
             rep_bal['1']['recall'],  rep_bal['1']['f1-score']]

x = np.arange(len(metricas))
w = 0.35
axes[2].bar(x - w/2, vals_base, w, label="Sin corrección", color="#5b9bd5")
axes[2].bar(x + w/2, vals_bal,  w, label="Con balanceo",   color="#70ad47")
axes[2].set_xticks(x)
axes[2].set_xticklabels(metricas, fontsize=10)
axes[2].set_ylim(0, 1.15)
axes[2].set_ylabel("Valor")
axes[2].set_title("Comparación de Métricas\nBase vs. Balanceado", fontsize=13, fontweight="bold")
axes[2].legend()
axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
axes[2].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("grafico_resultados.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nGráfico 1 guardado: grafico_resultados.png")

# --- Gráfico 1b: Solo matriz de confusión del modelo base ---
fig3, ax3 = plt.subplots(figsize=(5, 4))
sns.heatmap(cm_base, annot=True, fmt="d", cmap="Blues", ax=ax3,
            xticklabels=["Sin dislexia", "Con dislexia"],
            yticklabels=["Sin dislexia", "Con dislexia"])
ax3.set_title("Matriz de Confusión\nModelo Base (sin corrección)", fontsize=12, fontweight="bold")
ax3.set_ylabel("Valor Real")
ax3.set_xlabel("Predicción")
plt.tight_layout()
plt.savefig("grafico_base.png", dpi=150, bbox_inches="tight")
plt.close()
print("Gráfico 1b guardado: grafico_base.png")

# --- Gráfico 2: Visualización del árbol ---
fig2, ax2 = plt.subplots(figsize=(22, 9))
plot_tree(modelo,
          feature_names=features,
          class_names=["Sin dislexia", "Con dislexia"],
          filled=True, rounded=True, fontsize=6, ax=ax2)
ax2.set_title("Árbol de Decisión — Dificultades Lectoras",
              fontsize=16, fontweight="bold")
plt.savefig("arbol_decision.png", dpi=150, bbox_inches="tight")
plt.close()
print("Gráfico 2 guardado: arbol_decision.png")


# --- Gráfico 3: Importancia de variables ---
importancias = modelo.feature_importances_

# Ordenar de mayor a menor
indices = importancias.argsort()
features_ordenados = [features[i] for i in indices]
importancias_ordenadas = importancias[indices]

fig4, ax4 = plt.subplots(figsize=(6, 4))
bars = ax4.barh(features_ordenados, importancias_ordenadas, color="#5b9bd5")

# Agregar el valor exacto al final de cada barra
for bar, val in zip(bars, importancias_ordenadas):
    ax4.text(val + 0.005, bar.get_y() + bar.get_height()/2,
             f"{val:.2f}", va='center', fontsize=10)

ax4.set_xlabel("Importancia (Gini)")
ax4.set_xlim(0, 0.5)
ax4.set_title("Importancia de Variables\nModelo Base", fontsize=13, fontweight="bold")
ax4.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("grafico_importancia.png", dpi=150, bbox_inches="tight")
plt.close()
print("Gráfico 3 guardado: grafico_importancia.png")

# --- Gráfico 4: Distribución de clases en el dataset ---
fig5, ax5 = plt.subplots(figsize=(5, 4))
clases = ['Sin dislexia', 'Con dislexia']
cantidades = [y.value_counts()[0], y.value_counts()[1]]
colores = ['#5b9bd5', '#ed7d31']
bars2 = ax5.bar(clases, cantidades, color=colores)
for bar, val in zip(bars2, cantidades):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
             f"{val}\n({val/sum(cantidades)*100:.1f}%)",
             ha='center', fontsize=11)
ax5.set_ylabel("Cantidad de alumnos")
ax5.set_title("Distribución de Clases en el Dataset", fontsize=13, fontweight="bold")
ax5.set_ylim(0, max(cantidades) * 1.2)
ax5.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("grafico_distribucion.png", dpi=150, bbox_inches="tight")
plt.close()
print("Gráfico 4 guardado: grafico_distribucion.png")



# --- Gráfico 5: Comparación desktop vs tablet ---
n_desktop = len(df_desktop)
n_tablet  = len(df_tablet)
dis_desktop = df_desktop['Dyslexia'].value_counts().get('Yes', 0)
dis_tablet  = df_tablet['Dyslexia'].value_counts().get('Yes', 0)

fig6, axes6 = plt.subplots(1, 2, figsize=(10, 4))
dispositivos = ['Desktop', 'Tablet']
totales = [n_desktop, n_tablet]
con_dis = [dis_desktop, dis_tablet]
sin_dis = [n_desktop - dis_desktop, n_tablet - dis_tablet]

axes6[0].bar(dispositivos, totales, color=['#5b9bd5','#ed7d31'])
for i, (bar, val) in enumerate(zip(axes6[0].patches, totales)):
    axes6[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                  str(val), ha='center', fontsize=11)
axes6[0].set_title("Registros por dispositivo", fontweight="bold")
axes6[0].set_ylabel("Cantidad de alumnos")
axes6[0].grid(axis='y', alpha=0.3)

x = np.arange(2)
w = 0.35
axes6[1].bar(x - w/2, sin_dis, w, label='Sin dislexia', color='#5b9bd5')
axes6[1].bar(x + w/2, con_dis, w, label='Con dislexia', color='#ed7d31')
axes6[1].set_xticks(x)
axes6[1].set_xticklabels(dispositivos)
axes6[1].set_title("Distribución de clases por dispositivo", fontweight="bold")
axes6[1].set_ylabel("Cantidad de alumnos")
axes6[1].legend()
axes6[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("grafico_dispositivos.png", dpi=150, bbox_inches="tight")
plt.close()
print("Gráfico 5 guardado: grafico_dispositivos.png")

# --- Gráfico 6: Análisis de umbral ---
from sklearn.metrics import precision_score, recall_score
y_proba_bal = modelo_balanceado.predict_proba(X_test)[:, 1]
umbrales = [0.30, 0.35, 0.40, 0.45, 0.50]
resultados_umbral = []
for u in umbrales:
    y_u = (y_proba_bal >= u).astype(int)
    resultados_umbral.append({
        'Umbral': u,
        'Recall': recall_score(y_test, y_u),
        'Precisión': precision_score(y_test, y_u, zero_division=0),
        'Exactitud': accuracy_score(y_test, y_u)
    })
df_umbral = pd.DataFrame(resultados_umbral)
print("\n=== ANÁLISIS DE UMBRAL ===")
print(df_umbral.round(2).to_string(index=False))

fig7, ax7 = plt.subplots(figsize=(7, 4))
ax7.plot(df_umbral['Umbral'], df_umbral['Recall'],    marker='o', label='Recall (dislexia)',    color='#ed7d31')
ax7.plot(df_umbral['Umbral'], df_umbral['Precisión'], marker='s', label='Precisión (dislexia)', color='#5b9bd5')
ax7.plot(df_umbral['Umbral'], df_umbral['Exactitud'], marker='^', label='Exactitud global',     color='#70ad47')
ax7.set_xlabel("Umbral de clasificación")
ax7.set_ylabel("Valor")
ax7.set_title("Impacto del Umbral sobre las Métricas\nModelo Balanceado", fontsize=13, fontweight="bold")
ax7.legend()
ax7.grid(alpha=0.3)
ax7.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
plt.tight_layout()
plt.savefig("grafico_umbral.png", dpi=150, bbox_inches="tight")
plt.close()
print("Gráfico 6 guardado: grafico_umbral.png")
# --- Estadísticas descriptivas por clase ---
print("\n=== ESTADÍSTICAS DESCRIPTIVAS POR CLASE ===")
print(df[features + ['Dyslexia']].groupby('Dyslexia')[features].mean().round(3))

# --- Gráfico 7: Comparación 3 modelos ---
rep_sm = cr(y_test, y_pred_sm, output_dict=True)
metricas3 = ["Exactitud", "Precisión\n(dislexia)", "Recall\n(dislexia)", "F1\n(dislexia)"]
vals_sm = [rep_sm['accuracy'], rep_sm['1']['precision'],
           rep_sm['1']['recall'], rep_sm['1']['f1-score']]

x3 = np.arange(len(metricas3))
w3 = 0.25
fig8, ax8 = plt.subplots(figsize=(10, 5))
ax8.bar(x3 - w3, vals_base, w3, label="Base", color="#5b9bd5")
ax8.bar(x3,      vals_bal,  w3, label="Balanceado", color="#70ad47")
ax8.bar(x3 + w3, vals_sm,   w3, label="SMOTE", color="#ed7d31")
ax8.set_xticks(x3)
ax8.set_xticklabels(metricas3, fontsize=10)
ax8.set_ylim(0, 1.15)
ax8.set_ylabel("Valor")
ax8.set_title("Comparación de los 3 Modelos", fontsize=13, fontweight="bold")
ax8.legend()
ax8.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax8.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("grafico_3modelos.png", dpi=150, bbox_inches="tight")
plt.close()
print("Gráfico 7 guardado: grafico_3modelos.png")
# ============================================================
# PASO 8: FUNCIÓN DE RECOMENDACIÓN DE DIFICULTAD
# Módulo de recomendación pedagógica: transforma la salida del modelo en acción educativa
# ============================================================

def recomendar_nivel(edad, missrate, hits):
    # recibe los datos de un alumno y devuelve el nivel sugerido
    datos = pd.DataFrame([[edad, missrate, hits]],
                         columns=features)
    prediccion = modelo_balanceado.predict(datos)[0]
    probabilidad = modelo_balanceado.predict_proba(datos)[0]

    print("\n" + "=" * 50)
    print("RECOMENDADOR DE NIVEL DE DIFICULTAD")
    print("=" * 50)
    print(f"  Edad          : {edad} años")
    print(f"  Tasa de error : {missrate:.2f}")
    print(f"  Hits promedio : {hits:.1f}")
    print()

    if prediccion == 1:
        print("  → Predicción: POSIBLE DISLEXIA DETECTADA")
        print("  → Nivel recomendado: BÁSICO (ejercicios más simples)")
        print(f"  → Confianza del modelo: {probabilidad[1]:.0%}")
    else:
        if hits >= 7.0 and missrate <= 20.0: # Umbrales basados en percentil 75 y 50 de hits del grupo sin dislexia
            print("  → Predicción: Rendimiento ALTO")
            print("  → Nivel recomendado: AVANZADO")
        elif hits >= 4.0 and missrate <= 50.0:
            print("  → Predicción: Rendimiento MEDIO")
            print("  → Nivel recomendado: INTERMEDIO")
        else:
            print("  → Predicción: Rendimiento BAJO")
            print("  → Nivel recomendado: BÁSICO")
        print(f"  → Confianza del modelo: {probabilidad[0]:.0%}")
    print("=" * 50)

# --- Ejemplos de uso ---
print("\n\nEJEMPLOS DE USO DEL RECOMENDADOR:")

# Alumno con muchos errores (posible dislexia)
recomendar_nivel(edad=9,  missrate=7.5, hits=2.0)

# Alumno con rendimiento medio
recomendar_nivel(edad=11, missrate=3.5, hits=5.0)

# Alumno con alto rendimiento
recomendar_nivel(edad=13, missrate=0.8, hits=9.0)
