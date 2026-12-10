import csv
import os
from typing import Dict, List
import matplotlib
matplotlib.use("MacOSX")
import matplotlib.pyplot as plt
import numpy as np


def graficar_convergencia(
    resultados_corridas: List[Dict[str, object]],
    dist_voraz: float,
    dist_aleatoria: float,
    salida_png: str = "results/convergencia.png",
    mostrar_ventana: bool = True,
) -> None:
    """Genera la gráfica de convergencia (mejor distancia y promedio poblacional por generación)."""
    os.makedirs(os.path.dirname(salida_png), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax1 = axes[0]
    for idx, res in enumerate(resultados_corridas, start=1):
        params = res["parametros"]
        hist_mejor = res["historial_mejor_dist"]
        gens = np.arange(1, len(hist_mejor) + 1)
        ax1.plot(
            gens,
            hist_mejor,
            linewidth=2,
            label=f"Corrida {idx} (mut={params.prob_mutacion}, {params.tipo_mutacion}, seed={params.semilla})",
        )

    ax1.axhline(dist_voraz, color="black", linestyle="--", linewidth=1.5, label=f"Vecino más cercano ({dist_voraz:.1f})")
    ax1.axhline(dist_aleatoria, color="gray", linestyle=":", linewidth=1.5, label=f"Búsqueda aleatoria ({dist_aleatoria:.1f})")
    ax1.set_title("Convergencia: Mejor Distancia Total")
    ax1.set_xlabel("Generación")
    ax1.set_ylabel("Distancia Euclidiana Total")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2 = axes[1]
    for idx, res in enumerate(resultados_corridas, start=1):
        hist_prom = res["historial_prom_dist"]
        gens = np.arange(1, len(hist_prom) + 1)
        ax2.plot(gens, hist_prom, linewidth=1.8, alpha=0.9, label=f"Corrida {idx} (Promedio)")

    ax2.set_title("Evolución de la Distancia Promedio de la Población")
    ax2.set_xlabel("Generación")
    ax2.set_ylabel("Distancia Promedio")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(salida_png, dpi=200)
    if mostrar_ventana:
        plt.show()
    else:
        plt.close(fig)


def graficar_comparacion_rutas(
    coords: np.ndarray,
    nombres: List[str],
    ruta_aleatoria: List[int],
    dist_aleatoria: float,
    ruta_voraz: List[int],
    dist_voraz: float,
    ruta_ag: List[int],
    dist_ag: float,
    salida_png: str = "results/comparacion_rutas.png",
    mostrar_ventana: bool = True,
) -> None:
    """Compara visualmente las rutas obtenidas por búsqueda aleatoria, vecino más cercano y AG."""
    os.makedirs(os.path.dirname(salida_png), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    escenarios = [
        ("Búsqueda Aleatoria", ruta_aleatoria, dist_aleatoria, "#7f7f7f"),
        ("Vecino Más Cercano (Voraz)", ruta_voraz, dist_voraz, "#d95f02"),
        ("Algoritmo Genético (Mejor)", ruta_ag, dist_ag, "#1b9e77"),
    ]

    for ax, (titulo, ruta, dist, color) in zip(axes, escenarios):
        ciclo = ruta + [ruta[0]]
        xs = coords[ciclo, 0]
        ys = coords[ciclo, 1]

        ax.plot(xs, ys, "-o", color=color, markersize=5, linewidth=1.5, alpha=0.85)
        ax.scatter(coords[0, 0], coords[0, 1], c="red", s=120, marker="s", zorder=5, label="Almacén (0)")

        for idx_nodo, (x_val, y_val) in enumerate(coords):
            ax.annotate(str(idx_nodo), (x_val, y_val), textcoords="offset points", xytext=(4, 4), fontsize=7)

        ax.set_title(f"{titulo}\nDistancia: {dist:.2f}")
        ax.set_xlabel("Coordenada X")
        ax.set_ylabel("Coordenada Y")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    plt.tight_layout()
    plt.savefig(salida_png, dpi=200)
    if mostrar_ventana:
        plt.show()
    else:
        plt.close(fig)


def guardar_resumen_csv(
    filas: List[Dict[str, object]],
    salida_csv: str = "results/resumen_experimentos.csv",
) -> None:
    """Guarda la tabla resumen de experimentos para facilitar la redacción del informe."""
    os.makedirs(os.path.dirname(salida_csv), exist_ok=True)
    if not filas:
        return
    with open(salida_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        writer.writeheader()
        writer.writerows(filas)
