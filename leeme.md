# UIII Act 10: Aprendizaje Semisupervisado - Clasificación de Candidatos en Reclutamiento Técnico (Ejercicio No. 55)
**Alumno:** Arath Valenzuela  
**Número de Control:** 0148  

## Descripción del Problema
En los procesos de reclutamiento técnico, evaluar manualmente el perfil completo de decenas o cientos de postulantes consume mucho tiempo. En este ejercicio contamos con **12 candidatos**, de los cuales únicamente **4 han sido evaluados** por recursos humanos (`2` aprobados a entrevista final y `2` descartados), mientras que los **8 restantes** aún no tienen etiqueta (`-1`). Mediante **Aprendizaje Semisupervisado (`SelfTrainingClassifier`)**, el modelo aprende de los casos revisados para clasificar automáticamente al resto de los aspirantes.

---

## Pasos de Implementación

### 1. Estructura del Proyecto y Entorno Virtual
Se creó la carpeta del proyecto con un entorno virtual aislado (`.venv-0148`) y las dependencias (`numpy`, `pandas`, `matplotlib`, `seaborn` y `scikit-learn`) registradas en `requirements.txt`.

### 2. Creación del Conjunto de Datos (`datos-0148/candidatos-0148.csv`)
Se estructuró un `DataFrame` con los 12 registros del Ejercicio No. 55 utilizando dos características principales (`Puntaje_Prueba_Codigo` y `Anos_Experiencia_Tech`):
* **Entrevista Final (`1`):** 2 candidatos conocidos (`HR-001` y `HR-002`) con puntajes altos ($\ge 88$) y 4 a 5 años de experiencia.
* **Descartado (`0`):** 2 candidatos conocidos (`HR-003` y `HR-004`) con puntajes bajos ($\le 42$) y poca experiencia (0 a 1 año).
* **Sin Etiquetar (`-1`):** 8 candidatos pendientes de evaluación (`HR-005` a `HR-012`).

### 3. Escalado de Características
Se aplicó `StandardScaler()` sobre `Puntaje_Prueba_Codigo` y `Anos_Experiencia_Tech` para estandarizar ambas variables antes del entrenamiento.

### 4. Entrenamiento Semisupervisado (`SelfTrainingClassifier`)
Se configuró un `RandomForestClassifier` (100 árboles) dentro de `SelfTrainingClassifier(threshold=0.85)`. El algoritmo evaluó a los 8 candidatos sin etiqueta y propagó la clasificación automáticamente al superar el umbral de confianza del 85%.
![alt text](image.png)

### 5. Resultados Obtenidos

**Resumen de etiquetas iniciales:**
* **Sin Etiquetar (-1):** 8
* **Entrevista Final (1):** 2
* **Descartado (0):** 2

**Resultados tras el auto-entrenamiento:**
* **Entrevista Final:** 6 candidatos (`HR-001`, `HR-002`, `HR-005`, `HR-006`, `HR-007`, `HR-008`)

* **Descartado:** 6 candidatos (`HR-003`, `HR-004`, `HR-009`, `HR-010`, `HR-011`, `HR-012`)
  
![alt text](image-1.png)


**Tabla completa de clasificación:**

![alt text](image-2.png)

### 6. Visualización Comparativa (Gráficas)
En la siguiente gráfica se muestra la separación de los candidatos: a la izquierda los 8 postulantes sin evaluar (gris) junto a los 4 iniciales, y a la derecha la clasificación final obtenida por el modelo (azul para entrevista final y rojo para descartados):
![Resultados Reclutamiento Semisupervisado](datos-0148/resultado-reclutamiento-0148.png)

### 7. Estructura del proyecto 
![alt text](image-3.png)
