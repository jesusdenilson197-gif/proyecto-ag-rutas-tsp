from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np
from src.generador_datos import distancia_total_ruta


@dataclass
class ParametrosAG:
    tamano_poblacion: int = 120
    generaciones: int = 250
    prob_cruce: float = 0.85
    prob_mutacion: float = 0.25
    tamano_torneo: int = 3
    elitismo: int = 2
    tipo_mutacion: str = "inversion"  # "inversion" o "intercambio"
    semilla: int = 42
    nodo_inicio: int = 0


class AlgoritmoGeneticoTSP:
    """Implementación propia de un Algoritmo Genético para optimización de rutas (TSP)."""

    def __init__(self, matriz_distancias: np.ndarray, parametros: ParametrosAG) -> None:
        self.matriz_distancias = matriz_distancias
        self.num_nodos = matriz_distancias.shape[0]
        self.params = parametros
        self.rng = np.random.default_rng(parametros.semilla)
        self.nodos_visita = [i for i in range(self.num_nodos) if i != parametros.nodo_inicio]

    def _crear_individuo(self) -> List[int]:
        perm = [int(x) for x in self.rng.permutation(self.nodos_visita)]
        return [self.params.nodo_inicio] + perm

    def _crear_poblacion_inicial(self) -> List[List[int]]:
        return [self._crear_individuo() for _ in range(self.params.tamano_poblacion)]

    def _distancia(self, individuo: List[int]) -> float:
        return distancia_total_ruta(individuo, self.matriz_distancias)

    def _aptitud(self, distancia: float) -> float:
        """Aptitud a maximizar: inverso de la distancia total."""
        return 1.0 / max(distancia, 1e-9)

    def _seleccion_torneo(self, poblacion: List[List[int]], distancias: List[float]) -> List[int]:
        indices = self.rng.choice(len(poblacion), size=self.params.tamano_torneo, replace=False)
        mejor_idx = int(indices[0])
        for idx in indices[1:]:
            idx_int = int(idx)
            if distancias[idx_int] < distancias[mejor_idx]:
                mejor_idx = idx_int
        return list(poblacion[mejor_idx])

    def _cruce_ox1(self, padre1: List[int], padre2: List[int]) -> List[int]:
        """Order Crossover (OX1) respetando el nodo de inicio fijo en la posición 0."""
        if self.rng.random() > self.params.prob_cruce:
            return list(padre1)

        visita1 = padre1[1:]
        visita2 = padre2[1:]
        longitud = len(visita1)
        if longitud < 2:
            return list(padre1)

        corte_a, corte_b = sorted(int(x) for x in self.rng.choice(longitud, size=2, replace=False))
        hijo_visita: List[int] = [-1] * longitud
        hijo_visita[corte_a : corte_b + 1] = visita1[corte_a : corte_b + 1]

        segmento_set = set(hijo_visita[corte_a : corte_b + 1])
        pos_p2 = (corte_b + 1) % longitud
        pos_hijo = (corte_b + 1) % longitud

        while -1 in hijo_visita:
            gen = visita2[pos_p2]
            if gen not in segmento_set:
                hijo_visita[pos_hijo] = gen
                pos_hijo = (pos_hijo + 1) % longitud
            pos_p2 = (pos_p2 + 1) % longitud

        return [self.params.nodo_inicio] + hijo_visita

    def _mutar(self, individuo: List[int]) -> List[int]:
        """Aplica mutación por inversión (2-opt) o intercambio (swap) en los nodos de visita."""
        mutado = list(individuo)
        if self.rng.random() > self.params.prob_mutacion:
            return mutado

        visita = mutado[1:]
        longitud = len(visita)
        if longitud < 2:
            return mutado

        i, j = sorted(int(x) for x in self.rng.choice(longitud, size=2, replace=False))
        if i == j:
            j = (i + 1) % longitud
            if i > j:
                i, j = j, i

        if self.params.tipo_mutacion == "intercambio":
            visita[i], visita[j] = visita[j], visita[i]
        else:
            visita[i : j + 1] = reversed(visita[i : j + 1])

        return [self.params.nodo_inicio] + visita

    def ejecutar(self) -> Dict[str, object]:
        poblacion = self._crear_poblacion_inicial()
        historial_mejor_dist: List[float] = []
        historial_prom_dist: List[float] = []
        historial_mejor_aptitud: List[float] = []
        historial_prom_aptitud: List[float] = []

        mejor_global_ruta: List[int] = []
        mejor_global_dist = float("inf")

        for _gen in range(self.params.generaciones):
            distancias = [self._distancia(ind) for ind in poblacion]
            aptitudes = [self._aptitud(d) for d in distancias]

            orden_indices = sorted(range(len(poblacion)), key=lambda idx: distancias[idx])
            mejor_gen_dist = distancias[orden_indices[0]]
            mejor_gen_ruta = list(poblacion[orden_indices[0]])

            if mejor_gen_dist < mejor_global_dist:
                mejor_global_dist = mejor_gen_dist
                mejor_global_ruta = mejor_gen_ruta

            historial_mejor_dist.append(mejor_global_dist)
            historial_prom_dist.append(float(np.mean(distancias)))
            historial_mejor_aptitud.append(self._aptitud(mejor_global_dist))
            historial_prom_aptitud.append(float(np.mean(aptitudes)))

            # Elitismo
            nueva_poblacion: List[List[int]] = [
                list(poblacion[orden_indices[k]])
                for k in range(min(self.params.elitismo, len(poblacion)))
            ]

            # Generación de descendencia
            while len(nueva_poblacion) < self.params.tamano_poblacion:
                padre1 = self._seleccion_torneo(poblacion, distancias)
                padre2 = self._seleccion_torneo(poblacion, distancias)
                hijo = self._cruce_ox1(padre1, padre2)
                hijo = self._mutar(hijo)
                nueva_poblacion.append(hijo)

            poblacion = nueva_poblacion

        return {
            "mejor_ruta": mejor_global_ruta,
            "mejor_distancia": mejor_global_dist,
            "mejor_aptitud": self._aptitud(mejor_global_dist),
            "historial_mejor_dist": historial_mejor_dist,
            "historial_prom_dist": historial_prom_dist,
            "historial_mejor_aptitud": historial_mejor_aptitud,
            "historial_prom_aptitud": historial_prom_aptitud,
            "parametros": self.params,
        }
