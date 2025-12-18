# Predictor de Supervivencia del Titanic 🚢

Esta es una aplicación de consola en Python que predice la probabilidad de supervivencia de un pasajero del Titanic utilizando modelos de Machine Learning previamente entrenados.

## 📋 Descripción

El programa permite al usuario interactuar con diferentes modelos de IA (entrenados en plataformas como Azure ML, Google Cloud Vertex AI y AWS SageMaker) para estimar si un pasajero sobreviviría al naufragio basándose en sus características personales y detalles del viaje.

## 🚀 Características

- **Selección de Modelos**: Elige entre diferentes modelos disponibles (`.pkl`) en el directorio.
- **Entrada de Datos Interactiva**: Introduce fácilmente los datos del pasajero (Clase, Sexo, Edad, Familia, Tarifa, Puerto).
- **Predicción Detallada**: Muestra si el pasajero sobreviviría o no, junto con el porcentaje de probabilidad.
- **Normalización Automática**: Los datos de entrada son procesados y normalizados automáticamente para coincidir con el entrenamiento de los modelos.

## 🛠️ Requisitos

Para ejecutar este programa necesitas **Python 3.x** y las siguientes librerías instaladas:

```bash
pip install pandas numpy joblib
```

## 📦 Archivos de Modelos
El programa busca automáticamente los siguientes archivos de modelos en el directorio actual:
- `azure_titanic_model.pkl` (Azure ML)
- `cloud_titanic_model.pkl` (Google Cloud Vertex AI)
- `aws_titanic_model.pkl` (AWS SageMaker)

Asegúrate de tener al menos uno de estos archivos presente para que el predictor funcione.

## ▶️ Uso

1. Abre una terminal en la carpeta del proyecto.
2. Ejecuta el script principal:

```bash
python predictor_titanic.py
```

3. Sigue las instrucciones en pantalla para seleccionar un modelo e introducir los datos del pasajero.

## 📝 Ejemplo de Uso

```text
============================================================
  PREDICTOR DE SUPERVIVENCIA DEL TITANIC
  Selección de Modelo de Machine Learning
============================================================

Modelos disponibles:
  1. Azure ML                  ✅ Disponible
...
Selecciona el modelo a usar (1-3): 1
```

## 📊 Datos Considerados
El modelo toma en cuenta los siguientes factores para su predicción:
- Clase del billete (1ª, 2ª, 3ª)
- Género y Edad
- Tamaño de la familia a bordo (Hermanos, Cónyuges, Padres, Hijos)
- Tarifa del billete
- Puerto de embarque (Cherbourg, Queenstown, Southampton)
