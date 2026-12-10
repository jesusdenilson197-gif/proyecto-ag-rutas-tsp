import os
from typing import Dict, List
from src.algoritmo_genetico import AlgoritmoGeneticoTSP, ParametrosAG
from src.generador_datos import (
    cargar_puntos_entrega,
    construir_matriz_distancias,
    generar_puntos_entrega,
)
from src.graficas import (
    graficar_comparacion_rutas,
    graficar_convergencia,
    guardar_resumen_csv,
    mostrar_figuras_juntas,
)
from src.linea_base import busqueda_aleatoria, vecino_mas_cercano


def main() -> None:
    ruta_csv = "data/puntos_entrega.csv"
    if not os.path.exists(ruta_csv):
        generar_puntos_entrega(num_clientes=25, semilla=42, archivo_salida=ruta_csv)

    coords, nombres = cargar_puntos_entrega(ruta_csv)
    matriz_dist = construir_matriz_distancias(coords)
    num_nodos = len(coords)

    # Líneas base
    res_aleatoria = busqueda_aleatoria(matriz_dist, num_nodos=num_nodos, iteraciones=5000, semilla=42)
    res_voraz = vecino_mas_cercano(matriz_dist, num_nodos=num_nodos, nodo_inicio=0)

    dist_aleatoria = float(res_aleatoria["mejor_distancia"])
    dist_voraz = float(res_voraz["mejor_distancia"])

    # 3 corridas experimentales con distintos parámetros y semillas
    configuraciones = [
        ParametrosAG(
            tamano_poblacion=120,
            generaciones=250,
            prob_cruce=0.85,
            prob_mutacion=0.15,
            tamano_torneo=3,
            elitismo=2,
            tipo_mutacion="intercambio",
            semilla=101,
        ),
        ParametrosAG(
            tamano_poblacion=120,
            generaciones=250,
            prob_cruce=0.85,
            prob_mutacion=0.25,
            tamano_torneo=3,
            elitismo=2,
            tipo_mutacion="inversion",
            semilla=202,
        ),
        ParametrosAG(
            tamano_poblacion=160,
            generaciones=250,
            prob_cruce=0.90,
            prob_mutacion=0.30,
            tamano_torneo=4,
            elitismo=3,
            tipo_mutacion="inversion",
            semilla=303,
        ),
    ]

    resultados_ag: List[Dict[str, object]] = []
    filas_resumen: List[Dict[str, object]] = [
        {
            "metodo": "Búsqueda Aleatoria (5,000 iter.)",
            "semilla": 42,
            "poblacion": "-",
            "generaciones": "-",
            "prob_cruce": "-",
            "prob_mutacion": "-",
            "tipo_mutacion": "-",
            "mejor_distancia": round(dist_aleatoria, 2),
            "aptitud_max": round(1.0 / dist_aleatoria, 6),
            "mejora_vs_voraz_pct": round(((dist_voraz - dist_aleatoria) / dist_voraz) * 100, 2),
        },
        {
            "metodo": "Vecino Más Cercano (Voraz)",
            "semilla": 42,
            "poblacion": "-",
            "generaciones": "-",
            "prob_cruce": "-",
            "prob_mutacion": "-",
            "tipo_mutacion": "-",
            "mejor_distancia": round(dist_voraz, 2),
            "aptitud_max": round(1.0 / dist_voraz, 6),
            "mejora_vs_voraz_pct": 0.0,
        },
    ]

    for idx, cfg in enumerate(configuraciones, start=1):
        ag = AlgoritmoGeneticoTSP(matriz_dist, cfg)
        res = ag.ejecutar()
        resultados_ag.append(res)

        mejor_dist = float(res["mejor_distancia"])
        mejora_pct = ((dist_voraz - mejor_dist) / dist_voraz) * 100.0

        filas_resumen.append(
            {
                "metodo": f"AG Corrida {idx}",
                "semilla": cfg.semilla,
                "poblacion": cfg.tamano_poblacion,
                "generaciones": cfg.generaciones,
                "prob_cruce": cfg.prob_cruce,
                "prob_mutacion": cfg.prob_mutacion,
                "tipo_mutacion": cfg.tipo_mutacion,
                "mejor_distancia": round(mejor_dist, 2),
                "aptitud_max": round(float(res["mejor_aptitud"]), 6),
                "mejora_vs_voraz_pct": round(mejora_pct, 2),
            }
        )

    # Seleccionar la mejor ruta global entre las 3 corridas
    mejor_corrida = min(resultados_ag, key=lambda r: float(r["mejor_distancia"]))
    mejor_ruta_ag = list(mejor_corrida["mejor_ruta"])
    mejor_dist_ag = float(mejor_corrida["mejor_distancia"])

    fig_conv = graficar_convergencia(
        resultados_corridas=resultados_ag,
        dist_voraz=dist_voraz,
        dist_aleatoria=dist_aleatoria,
        salida_png="results/convergencia.png",
    )

    fig_rutas = graficar_comparacion_rutas(
        coords=coords,
        nombres=nombres,
        ruta_aleatoria=list(res_aleatoria["mejor_ruta"]),
        dist_aleatoria=dist_aleatoria,
        ruta_voraz=list(res_voraz["mejor_ruta"]),
        dist_voraz=dist_voraz,
        ruta_ag=mejor_ruta_ag,
        dist_ag=mejor_dist_ag,
        salida_png="results/comparacion_rutas.png",
    )

    guardar_resumen_csv(filas_resumen, salida_csv="results/resumen_experimentos.csv")

    print("=== RESUMEN DE RESULTADOS ===")
    for fila in filas_resumen:
        print(fila)
    print(f"\nMejor ruta encontrada por el AG (distancia {mejor_dist_ag:.2f}): {mejor_ruta_ag}")
    print("Archivos generados en results/: convergencia.png, comparacion_rutas.png, resumen_experimentos.csv")

    mostrar_figuras_juntas(fig_conv, fig_rutas)


if __name__ == "__main__":
    main()
