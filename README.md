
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
