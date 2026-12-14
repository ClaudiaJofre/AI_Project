# recommendation_system.py
# Sistema de recomendación de estilos musicales - Claudia Jofré

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Paso de Copilot, Mostrar que esta Activado en la Cuenta:

<img width="1290" height="724" alt="image" src="https://github.com/user-attachments/assets/2eba6228-6856-46e0-9ea6-d98f78f3ca1d" />

# Mostrar que se uso copilot para generar el codigo:
 le pregunte sobre una funcion del sistema

 <img width="1908" height="1014" alt="image" src="https://github.com/user-attachments/assets/919617d0-2be7-4cc9-9ec9-141f9913c1ba" />


 # Commits : 

 <img width="1877" height="976" alt="image" src="https://github.com/user-attachments/assets/297d1eab-f9cc-45c8-ac1d-02aab78efb22" />

 # Github Commit:

 <img width="1385" height="531" alt="image" src="https://github.com/user-attachments/assets/838a9ef4-678e-4833-a86c-cba48f28b9f4" />


 


# 1. Dataset de pistas musicales (bpm, nivel de energia, duracion en segundos)
pistas_musicales = {
    'bpm': [128, 75, 132, 80, 125, 70, 135, 82, 130, 78],
    'energia': [0.88, 0.32, 0.91, 0.38, 0.85, 0.28, 0.94, 0.40, 0.89, 0.35],
    'duracion_seg': [210, 245, 198, 260, 215, 250, 190, 255, 205, 240],
    'estilo': [
        'Electronica', 'Acustica', 'Electronica', 'Acustica', 'Electronica',
        'Acustica', 'Electronica', 'Acustica', 'Electronica', 'Acustica'
    ]
}

df_musica = pd.DataFrame(pistas_musicales)

# 2. Separar características (X) y variable objetivo (y)
X = df_musica[['bpm', 'energia', 'duracion_seg']]
y = df_musica['estilo']

# 3. Dividir en entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=21
)

# 4. Inicializar y entrenar el modelo de Regresión Logística
modelo_lr = LogisticRegression(random_state=21)
modelo_lr.fit(X_train, y_train)

# 5. Evaluar precisión del modelo
predicciones = modelo_lr.predict(X_test)
precision = accuracy_score(y_test, predicciones)
print(f"Precisión del modelo: {precision * 100:.2f}%")

# 6. Función de recomendación según parámetros de audio
def recomendar_estilo(bpm, energia, duracion_seg):
    pista_nueva = pd.DataFrame(
        [[bpm, energia, duracion_seg]],
        columns=['bpm', 'energia', 'duracion_seg']
    )
    return modelo_lr.predict(pista_nueva)[0]

# Ejemplo de ejecución
estilo_sugerido = recomendar_estilo(130, 0.90, 200)
print(f"Estilo musical recomendado: {estilo_sugerido}")
