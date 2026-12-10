from typing import Dict, List, Tuple
import numpy as np
from src.generador_datos import distancia_total_ruta


def busqueda_aleatoria(
    matriz_distancias: np.ndarray,
    num_nodos: int,
    iteraciones: int = 5000,
    semilla: int = 42,
    nodo_inicio: int = 0,
) -> Dict[str, object]:
    """Línea base 1: muestreo aleatorio de rutas cerradas iniciando en nodo_inicio."""
    rng = np.random.default_rng(semilla)
    otros_nodos = [i for i in range(num_nodos) if i != nodo_inicio]

    mejor_distancia = float("inf")
    mejor_ruta: List[int] = []
    historial_mejor: List[float] = []

    for _ in range(iteraciones):
        perm = list(rng.permutation(otros_nodos))
        ruta = [nodo_inicio] + [int(x) for x in perm]
        dist = distancia_total_ruta(ruta, matriz_distancias)
        if dist < mejor_distancia:
            mejor_distancia = dist
            mejor_ruta = ruta
        historial_mejor.append(mejor_distancia)

    return {
        "nombre": "Búsqueda Aleatoria",
        "mejor_distancia": mejor_distancia,
        "mejor_ruta": mejor_ruta,
        "historial_mejor": historial_mejor,
    }


def vecino_mas_cercano(
    matriz_distancias: np.ndarray,
    num_nodos: int,
    nodo_inicio: int = 0,
) -> Dict[str, object]:
    """Línea base 2: heurística constructiva voraz (Nearest Neighbor)."""
    visitados = {nodo_inicio}
    ruta = [nodo_inicio]
    actual = nodo_inicio

    while len(visitados) < num_nodos:
        siguiente = None
        menor_dist = float("inf")
        for candidato in range(num_nodos):
            if candidato not in visitados:
                d = float(matriz_distancias[actual, candidato])
                if d < menor_dist:
                    menor_dist = d
                    siguiente = candidato
        assert siguiente is not None
        ruta.append(siguiente)
        visitados.add(siguiente)
        actual = siguiente

    dist = distancia_total_ruta(ruta, matriz_distancias)
    return {
        "nombre": "Vecino Más Cercano (Voraz)",
        "mejor_distancia": dist,
        "mejor_ruta": ruta,
        "historial_mejor": [dist],
    }
