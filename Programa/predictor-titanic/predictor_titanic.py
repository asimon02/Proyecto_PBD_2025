"""
Aplicación de consola para predecir supervivencia en el Titanic
Modelos entrenados en Azure ML, Google Cloud y AWS SageMaker
"""

import joblib
import pandas as pd
import numpy as np
import os

def mostrar_modelos_disponibles():
    """Detectar qué modelos están disponibles"""
    modelos = {
        '1': {'nombre': 'Azure ML', 'archivo': 'azure_titanic_model.pkl', 'disponible': False},
        '2': {'nombre': 'Google Cloud Vertex AI', 'archivo': 'cloud_titanic_model.pkl', 'disponible': False},
        '3': {'nombre': 'AWS SageMaker', 'archivo': 'aws_titanic_model.pkl', 'disponible': False}
    }
    
    # Verificar qué modelos existen
    for key, modelo in modelos.items():
        if os.path.exists(modelo['archivo']):
            modelo['disponible'] = True
    
    return modelos

def seleccionar_modelo():
    """Permitir al usuario seleccionar el modelo a usar"""
    modelos = mostrar_modelos_disponibles()
    
    print("="*60)
    print("  PREDICTOR DE SUPERVIVENCIA DEL TITANIC")
    print("  Selección de Modelo de Machine Learning")
    print("="*60)
    print()
    print("Modelos disponibles:\n")
    
    modelos_validos = []
    for key, modelo in modelos.items():
        estado = "✅ Disponible" if modelo['disponible'] else "❌ No disponible"
        print(f"  {key}. {modelo['nombre']:<25} {estado}")
        if modelo['disponible']:
            modelos_validos.append(key)
    
    if not modelos_validos:
        print("\n❌ ERROR: No hay modelos disponibles.")
        print("   Asegúrate de tener al menos uno de estos archivos:")
        for modelo in modelos.values():
            print(f"   - {modelo['archivo']}")
        return None, None
    
    print()
    while True:
        seleccion = input("Selecciona el modelo a usar (1-3): ").strip()
        if seleccion in modelos_validos:
            modelo_seleccionado = modelos[seleccion]
            print(f"\n✅ Modelo seleccionado: {modelo_seleccionado['nombre']}")
            return modelo_seleccionado['archivo'], modelo_seleccionado['nombre']
        else:
            print("❌ Selección inválida. Elige un modelo disponible.")

def cargar_modelo(archivo):
    """Cargar el modelo seleccionado"""
    print(f"Cargando modelo desde {archivo}...")
    model = joblib.load(archivo)
    print("✅ Modelo cargado correctamente\n")
    return model

def normalizar_edad(edad):
    """Normalizar edad según el dataset original"""
    return (edad - 29) / 14

def normalizar_fare(fare):
    """Normalizar tarifa según el dataset original"""
    return (fare - 32) / 50

def normalizar_family_size(siblings, parents):
    """Normalizar tamaño de familia"""
    family = siblings + parents
    return (family - 0.9) / 1.6

def predecir_supervivencia(model, nombre_modelo):
    """Función principal de predicción"""
    
    print("\n" + "="*60)
    print("  PREDICCIÓN DE SUPERVIVENCIA")
    print(f"  Modelo: {nombre_modelo}")
    print("  Accuracy: 84.11%")
    print("="*60)
    print()
    
    # Recoger datos del usuario
    print("Introduce los datos del pasajero:\n")
    
    # Clase
    clase = int(input("Clase del billete (1=Primera, 2=Segunda, 3=Tercera): "))
    
    # Sexo
    sexo_input = input("Sexo (H/M): ").upper()
    sexo = 1 if sexo_input == 'H' else 0
    
    # Edad
    edad = float(input("Edad: "))
    edad_norm = normalizar_edad(edad)
    
    # Hermanos/cónyuge
    siblings = int(input("Número de hermanos/cónyuge a bordo: "))
    
    # Padres/hijos
    parents = int(input("Número de padres/hijos a bordo: "))
    
    # Tarifa
    fare = float(input("Tarifa pagada (en libras): "))
    fare_norm = normalizar_fare(fare)
    
    # Puerto de embarque
    print("\nPuerto de embarque:")
    print("  1. Cherbourg")
    print("  2. Queenstown")
    print("  3. Southampton")
    puerto = int(input("Selecciona (1-3): "))
    
    embarked_c = (puerto == 1)
    embarked_q = (puerto == 2)
    embarked_s = (puerto == 3)
    
    # Calcular variables derivadas
    adult_male = 1 if (sexo == 1 and edad >= 18) else 0
    family_size = normalizar_family_size(siblings, parents)
    is_alone = 1 if (siblings + parents == 0) else 0
    
    # Determinar clase
    class_first = (clase == 1)
    class_second = (clase == 2)
    class_third = (clase == 3)
    
    # Determinar categoría de persona
    who_child = (edad < 18)
    who_man = (sexo == 1 and edad >= 18)
    who_woman = (sexo == 0 and edad >= 18)
    
    # Crear DataFrame con las características
    pasajero = pd.DataFrame({
        'pclass': [clase],
        'sex': [sexo],
        'age': [edad_norm],
        'sibsp': [(siblings - 0.5) / 1.2],
        'parch': [(parents - 0.4) / 0.8],
        'fare': [fare_norm],
        'adult_male': [adult_male],
        'embarked_C': [embarked_c],
        'embarked_Q': [embarked_q],
        'embarked_S': [embarked_s],
        'class_First': [class_first],
        'class_Second': [class_second],
        'class_Third': [class_third],
        'who_child': [who_child],
        'who_man': [who_man],
        'who_woman': [who_woman],
        'family_size': [family_size],
        'is_alone': [is_alone]
    })
    
    # Hacer predicción
    prediccion = model.predict(pasajero)[0]
    probabilidades = model.predict_proba(pasajero)[0]
    
    # Mostrar resultados
    print("\n" + "="*60)
    print("  RESULTADO DE LA PREDICCIÓN")
    print(f"  Usando modelo: {nombre_modelo}")
    print("="*60)
    print()
    
    if prediccion == 1:
        print(f"✅ El pasajero SOBREVIVIRÍA")
        print(f"   Probabilidad de supervivencia: {probabilidades[1]*100:.1f}%")
        print(f"   Probabilidad de muerte: {probabilidades[0]*100:.1f}%")
    else:
        print(f"❌ El pasajero NO SOBREVIVIRÍA")
        print(f"   Probabilidad de muerte: {probabilidades[0]*100:.1f}%")
        print(f"   Probabilidad de supervivencia: {probabilidades[1]*100:.1f}%")
    
    print()
    print("="*60)
    
    # Factores importantes
    print("\n📊 Factores considerados:")
    print(f"   • Clase: {'Primera' if clase==1 else 'Segunda' if clase==2 else 'Tercera'}")
    print(f"   • Sexo: {'Hombre' if sexo==1 else 'Mujer'}")
    print(f"   • Edad: {edad} años")
    print(f"   • Viaja {'solo' if is_alone else 'acompañado'}")
    print(f"   • Tarifa: £{fare:.2f}")
    print()

# Ejecutar la aplicación
if __name__ == "__main__":
    try:
        # Seleccionar modelo
        archivo_modelo, nombre_modelo = seleccionar_modelo()
        
        if archivo_modelo is None:
            exit(1)
        
        # Cargar modelo
        model = cargar_modelo(archivo_modelo)
        
        # Primera predicción
        predecir_supervivencia(model, nombre_modelo)
        
        # Opción para hacer otra predicción
        while True:
            print()
            opcion = input("¿Qué deseas hacer?\n  1. Otra predicción (mismo modelo)\n  2. Cambiar modelo\n  3. Salir\nSelecciona (1-3): ").strip()
            
            if opcion == '1':
                print("\n" + "="*60 + "\n")
                predecir_supervivencia(model, nombre_modelo)
            elif opcion == '2':
                print("\n" + "="*60 + "\n")
                archivo_modelo, nombre_modelo = seleccionar_modelo()
                if archivo_modelo:
                    model = cargar_modelo(archivo_modelo)
                    predecir_supervivencia(model, nombre_modelo)
                else:
                    break
            elif opcion == '3':
                break
            else:
                print("❌ Opción inválida")
        
        print("\n¡Gracias por usar el predictor! 👋")
        
    except FileNotFoundError as e:
        print(f"❌ ERROR: No se encuentra el archivo del modelo")
        print(f"   Detalles: {e}")
    except Exception as e:
        print(f"❌ ERROR: {e}")