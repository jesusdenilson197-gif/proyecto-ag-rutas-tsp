import csv
import math
import os
from typing import Dict, List, Tuple
import numpy as np


def generar_puntos_entrega(
    num_clientes: int = 25,
    ancho_mapa: float = 100.0,
    alto_mapa: float = 100.0,
    semilla: int = 42,
    archivo_salida: str = "data/puntos_entrega.csv",
) -> List[Dict[str, object]]:
    """Genera un conjunto reproducible de puntos de entrega (índice 0 = almacén central)."""
    rng = np.random.default_rng(semilla)
    os.makedirs(os.path.dirname(archivo_salida), exist_ok=True)

    puntos: List[Dict[str, object]] = [
        {
            "id": 0,
            "nombre": "Almacen_Central",
            "x": round(ancho_mapa / 2.0, 2),
            "y": round(alto_mapa / 2.0, 2),
        }
    ]

    xs = rng.uniform(5.0, ancho_mapa - 5.0, size=num_clientes)
    ys = rng.uniform(5.0, alto_mapa - 5.0, size=num_clientes)

    for i in range(num_clientes):
        puntos.append(
            {
                "id": i + 1,
                "nombre": f"Cliente_{i + 1:02d}",
                "x": round(float(xs[i]), 2),
                "y": round(float(ys[i]), 2),
            }
        )

    with open(archivo_salida, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "nombre", "x", "y"])
        writer.writeheader()
        writer.writerows(puntos)

    return puntos


def cargar_puntos_entrega(archivo_csv: str = "data/puntos_entrega.csv") -> Tuple[np.ndarray, List[str]]:
    """Carga coordenadas (x, y) y nombres desde un archivo CSV."""
    coords: List[Tuple[float, float]] = []
    nombres: List[str] = []

    with open(archivo_csv, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            coords.append((float(row["x"]), float(row["y"])))
            nombres.append(row["nombre"])

    return np.array(coords, dtype=np.float64), nombres


def construir_matriz_distancias(coords: np.ndarray) -> np.ndarray:
    """Calcula la matriz de distancias euclidianas entre todos los nodos."""
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def distancia_total_ruta(ruta: List[int], matriz_distancias: np.ndarray) -> float:
    """Calcula la distancia total de un ciclo cerrado que inicia y termina en ruta[0]."""
    total = 0.0
    n = len(ruta)
    for i in range(n - 1):
        total += float(matriz_distancias[ruta[i], ruta[i + 1]])
    total += float(matriz_distancias[ruta[-1], ruta[0]])
    return total


if __name__ == "__main__":
    pts = generar_puntos_entrega()
    print(f"Generados {len(pts)} nodos (1 almacén + {len(pts) - 1} clientes) en data/puntos_entrega.csv")
