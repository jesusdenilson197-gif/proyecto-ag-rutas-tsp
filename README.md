# Optimización de Rutas de Reparto (TSP) con Algoritmo Genético

Este proyecto implementa desde cero un **Algoritmo Genético (AG)** en Python para resolver una instancia de optimización de rutas de entrega tipo **Problema del Agente Viajero (TSP)** con un almacén central y 25 puntos de entrega.

## Estructura del repositorio

```text
proyecto_ag_rutas/
├── data/
│   └── puntos_entrega.csv       # Dataset de coordenadas (generado automáticamente)
├── results/
│   ├── convergencia.png         # Gráfica de convergencia (mejor y promedio)
│   ├── comparacion_rutas.png    # Mapas comparativos de rutas
│   └── resumen_experimentos.csv # Tabla comparativa de corridas y líneas base
├── src/
│   ├── __init__.py
│   ├── generador_datos.py       # Generación, carga y matriz de distancias
│   ├── linea_base.py            # Búsqueda aleatoria y Vecino más cercano (voraz)
│   ├── algoritmo_genetico.py    # Operadores genéticos y ciclo evolutivo
│   └── graficas.py              # Generación de gráficas y tabla resumen
├── main.py                      # Punto de entrada ejecutable
├── requirements.txt             # Dependencias externas
└── README.md                    # Documentación de uso
```

## Requisitos e instalación

1. Asegúrate de tener **Python 3.10+** instalado.
2. Instala las dependencias:

```bash
pip install -r requirements.txt
```

## Ejecución

Desde la raíz del proyecto (`proyecto_ag_rutas/`), ejecuta:

```bash
python main.py
```

Al finalizar, encontrarás los resultados en la carpeta `results/`:
- `results/resumen_experimentos.csv`: métricas de cada corrida experimental y de las líneas base.
- `results/convergencia.png`: evolución de la mejor distancia y el promedio poblacional por generación.
- `results/comparacion_rutas.png`: visualización espacial de la ruta aleatoria, la ruta voraz y la ruta optimizada por el AG.
