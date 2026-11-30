"""
Algoritmos de ordenamiento de paradas.
======================================

Ordenar n paradas para minimizar el costo del circuito es el problema del
agente viajero (TSP), NP-difícil: hay (n−1)!/2 circuitos distintos. Con
12 paradas son 20 millones; con 20, más de 6·10^16. La fuerza bruta deja
de servir muy pronto, así que hacen falta heurísticas.

Lo que distingue a este módulo de una implementación cualquiera de TSP es
que **la función de costo es un parámetro**. El mismo algoritmo genético
puede minimizar kilómetros o minimizar litros de diésel sin cambiar una
línea. Eso es justamente lo que permite el experimento central del
repositorio: comparar el circuito que minimiza distancia contra el que
minimiza consumo, sobre las mismas paradas.

Todas las funciones reciben `costo`, una función que toma un orden de
paradas y devuelve un número a minimizar. `modelo.evaluar_ruta` y
`modelo.distancia_ruta` sirven para construirla.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Callable, Sequence

from modelo import Punto

# Una función de costo recibe un orden de paradas y devuelve el valor a
# minimizar (kilómetros, litros, pesos: lo que sea).
Costo = Callable[[Sequence[Punto]], float]

LIMITE_FUERZA_BRUTA = 9


# ---------------------------------------------------------------------------
# HEURÍSTICA CONSTRUCTIVA
# ---------------------------------------------------------------------------

def vecino_mas_cercano(paradas: Sequence[Punto], deposito: Punto,
                       costo: Costo) -> list[Punto]:
    """Construye una ruta tomando en cada paso la parada más barata.

    Es la heurística voraz clásica: desde donde esté, ir a la parada aún no
    visitada que menos encarezca la ruta parcial. Rápida y razonable, pero
    no óptima: las últimas paradas quedan dispersas y obligan a un regreso
    largo.

    La decisión se toma evaluando la función de costo sobre la ruta parcial,
    no sobre la distancia directa. Así la heurística respeta el criterio que
    se esté optimizando, incluso si es el consumo de combustible.

    Returns:
        Un orden de visita que contiene exactamente las paradas recibidas.
    """
    pendientes = list(paradas)
    ruta: list[Punto] = []

    while pendientes:
        mejor = min(pendientes, key=lambda p: costo(ruta + [p]))
        pendientes.remove(mejor)
        ruta.append(mejor)

    return ruta


# ---------------------------------------------------------------------------
# ÓPTIMO EXACTO
# ---------------------------------------------------------------------------

def fuerza_bruta(paradas: Sequence[Punto], deposito: Punto,
                 costo: Costo, limite: int = LIMITE_FUERZA_BRUTA) -> list[Punto]:
    """Evalúa todas las permutaciones y devuelve la mejor.

    Garantiza el óptimo global. Solo es utilizable con pocas paradas, por eso
    existe el límite: con 10 paradas son 362.880 circuitos, con 13 ya son
    casi 500 millones.

    Su valor real es servir de patrón de oro. Si el algoritmo genético
    encuentra el mismo costo que la fuerza bruta en los casos donde la
    fuerza bruta es computable, hay evidencia de que el genético funciona.

    POR QUÉ SE ENUMERAN n! Y NO (n−1)!
    ----------------------------------
    La optimización clásica del TSP fija una parada y permuta el resto,
    porque en un circuito simétrico todas las rotaciones cuestan lo mismo.
    Aquí **eso es falso**. El camión sale vacío y se va cargando, así que la
    posición absoluta de cada parada importa: recoger el contenedor grande
    primero o último cambia el peso con que se suben todas las cuestas
    siguientes. Rotar la ruta cambia su costo.

    Fijar un extremo descartaría soluciones válidas y devolvería un óptimo
    falso. Se detectó precisamente así: el algoritmo genético encontraba
    rutas más baratas que el supuesto óptimo exacto, lo que es imposible si
    el óptimo está bien calculado. La prueba
    `test_el_genetico_alcanza_el_optimo_global_minimizando_combustible`
    vigila que no vuelva a pasar.

    Raises:
        ValueError: Si hay más paradas que el límite permitido.
    """
    if len(paradas) > limite:
        raise ValueError(
            f"La fuerza bruta no es viable con {len(paradas)} paradas "
            f"(límite {limite}). Use algoritmo_genetico."
        )

    if len(paradas) <= 1:
        return list(paradas)

    mejor_orden = list(paradas)
    mejor_costo = costo(mejor_orden)

    for permutacion in itertools.permutations(paradas):
        c = costo(permutacion)
        if c < mejor_costo:
            mejor_costo, mejor_orden = c, list(permutacion)

    return mejor_orden


# ---------------------------------------------------------------------------
# BÚSQUEDA LOCAL
# ---------------------------------------------------------------------------

def dos_opt(orden: Sequence[Punto], costo: Costo,
            max_pasadas: int = 50) -> list[Punto]:
    """Mejora una ruta invirtiendo segmentos hasta que no haya mejora.

    El movimiento 2-opt toma dos posiciones i < j e invierte el tramo entre
    ellas. En una ruta donde el camino se cruza consigo mismo, invertir el
    tramo cruzado la acorta. Se repite hasta que ninguna inversión mejore:
    eso es un óptimo local respecto a este movimiento.

    Nota importante: con una función de costo asimétrica —y el consumo lo es,
    porque subir cuesta y bajar no— invertir un tramo cambia el costo de todo
    el tramo, no solo de sus dos extremos. Por eso se reevalúa la ruta
    completa en lugar de usar el atajo habitual de sumar y restar cuatro
    aristas.
    """
    mejor = list(orden)
    mejor_costo = costo(mejor)

    for _ in range(max_pasadas):
        mejoro = False
        for i in range(len(mejor) - 1):
            for j in range(i + 1, len(mejor)):
                candidato = mejor[:i] + mejor[i:j + 1][::-1] + mejor[j + 1:]
                c = costo(candidato)
                if c < mejor_costo - 1e-12:
                    mejor, mejor_costo, mejoro = candidato, c, True
        if not mejoro:
            break

    return mejor


# ---------------------------------------------------------------------------
# ALGORITMO GENÉTICO
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConfiguracionGenetica:
    """Parámetros del algoritmo genético.

    Attributes:
        poblacion: Número de individuos por generación.
        generaciones: Tope de generaciones.
        prob_mutacion: Probabilidad de mutar un hijo.
        elite: Cuántos de los mejores pasan intactos a la siguiente
            generación. Garantiza que la mejor solución nunca empeore.
        torneo: Tamaño del torneo de selección. Más grande significa más
            presión selectiva y menos diversidad.
        paciencia: Generaciones sin mejora tras las cuales se detiene.
        semilla: Semilla del generador aleatorio. Fijarla hace que dos
            corridas den exactamente el mismo resultado, requisito para
            que el experimento sea reproducible.
    """

    poblacion: int = 120
    generaciones: int = 600
    prob_mutacion: float = 0.25
    elite: int = 4
    torneo: int = 4
    paciencia: int = 80
    semilla: int | None = 42


def cruce_ox(padre: Sequence[Punto], madre: Sequence[Punto],
             rng: random.Random) -> list[Punto]:
    """Order Crossover: combina dos rutas conservando un tramo de una.

    Un cruce de un punto no sirve aquí, porque produciría rutas con paradas
    repetidas y otras ausentes. OX resuelve eso: copia un tramo contiguo del
    padre y rellena los huecos con las paradas restantes en el orden en que
    aparecen en la madre.

    Conserva dos cosas que importan en el TSP: subsecuencias del padre
    (tramos buenos que no conviene romper) y el orden relativo de la madre.
    """
    n = len(padre)
    if n < 3:
        return list(padre)

    i, j = sorted(rng.sample(range(n), 2))
    hijo: list[Punto | None] = [None] * n
    hijo[i:j + 1] = padre[i:j + 1]

    tomados = {id(p) for p in padre[i:j + 1]}
    faltantes = [p for p in madre if id(p) not in tomados]

    k = 0
    for pos in range(n):
        if hijo[pos] is None:
            hijo[pos] = faltantes[k]
            k += 1

    return hijo  # type: ignore[return-value]


def mutar(orden: Sequence[Punto], rng: random.Random) -> list[Punto]:
    """Aplica una mutación: intercambio de dos paradas o inversión de un tramo.

    El intercambio explora el vecindario inmediato. La inversión es un
    movimiento 2-opt aleatorio, que puede deshacer un cruce de la ruta en un
    solo paso. Alternar entre los dos evita que la población se estanque en
    un óptimo local.
    """
    hijo = list(orden)
    if len(hijo) < 2:
        return hijo

    i, j = sorted(rng.sample(range(len(hijo)), 2))
    if rng.random() < 0.5:
        hijo[i], hijo[j] = hijo[j], hijo[i]
    else:
        hijo[i:j + 1] = hijo[i:j + 1][::-1]

    return hijo


def _seleccion_torneo(poblacion: list[list[Punto]], costos: list[float],
                      k: int, rng: random.Random) -> list[Punto]:
    """Elige al mejor de k individuos tomados al azar.

    Da ventaja a los buenos sin descartar a los demás: un individuo mediocre
    puede ganar un torneo si le tocan rivales peores, y eso mantiene
    diversidad genética.
    """
    indices = rng.sample(range(len(poblacion)), min(k, len(poblacion)))
    ganador = min(indices, key=lambda i: costos[i])
    return poblacion[ganador]


def algoritmo_genetico(paradas: Sequence[Punto], deposito: Punto,
                       costo: Costo,
                       config: ConfiguracionGenetica | None = None) -> list[Punto]:
    """Busca un buen orden de visita mediante evolución de una población.

    El esquema es el estándar para TSP:

    1. Población inicial sembrada con la solución del vecino más cercano
       (para no partir de cero) más individuos aleatorios (para diversidad).
    2. Cada generación conserva la élite y produce el resto cruzando
       ganadores de torneo, con mutación probabilística.
    3. Se detiene si pasan `paciencia` generaciones sin mejorar.

    La élite garantiza monotonía: el mejor costo nunca empeora de una
    generación a la siguiente. Y la semilla fija hace la corrida
    reproducible, lo que es imprescindible para que los resultados del
    experimento se puedan verificar.

    Returns:
        El mejor orden encontrado.
    """
    config = config or ConfiguracionGenetica()
    rng = random.Random(config.semilla)

    paradas = list(paradas)
    if len(paradas) < 3:
        return paradas

    # Semilla voraz: un buen punto de partida ahorra muchas generaciones.
    poblacion = [vecino_mas_cercano(paradas, deposito, costo)]
    while len(poblacion) < config.poblacion:
        individuo = list(paradas)
        rng.shuffle(individuo)
        poblacion.append(individuo)

    costos = [costo(ind) for ind in poblacion]
    mejor_global = min(range(len(poblacion)), key=lambda i: costos[i])
    mejor_orden = list(poblacion[mejor_global])
    mejor_costo = costos[mejor_global]
    sin_mejora = 0

    for _ in range(config.generaciones):
        clasificados = sorted(range(len(poblacion)), key=lambda i: costos[i])
        nueva = [list(poblacion[i]) for i in clasificados[:config.elite]]

        while len(nueva) < config.poblacion:
            padre = _seleccion_torneo(poblacion, costos, config.torneo, rng)
            madre = _seleccion_torneo(poblacion, costos, config.torneo, rng)
            hijo = cruce_ox(padre, madre, rng)
            if rng.random() < config.prob_mutacion:
                hijo = mutar(hijo, rng)
            nueva.append(hijo)

        poblacion = nueva
        costos = [costo(ind) for ind in poblacion]

        i_mejor = min(range(len(poblacion)), key=lambda i: costos[i])
        if costos[i_mejor] < mejor_costo - 1e-12:
            mejor_costo = costos[i_mejor]
            mejor_orden = list(poblacion[i_mejor])
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= config.paciencia:
                break

    return mejor_orden


# ---------------------------------------------------------------------------
# PUNTO DE ENTRADA RECOMENDADO
# ---------------------------------------------------------------------------

def optimizar(paradas: Sequence[Punto], deposito: Punto, costo: Costo,
              config: ConfiguracionGenetica | None = None,
              reinicios: int = 3) -> list[Punto]:
    """Elige el algoritmo adecuado al tamaño del problema y pule el resultado.

    Con pocas paradas devuelve el óptimo exacto. Con muchas, corre el
    genético y le aplica 2-opt al final: el genético explora el espacio a lo
    grande y 2-opt limpia los cruces que queden. Es la combinación habitual
    y mejora de forma consistente el resultado del genético solo.

    POR QUÉ MULTIARRANQUE
    ---------------------
    El genético es una heurística: no garantiza el óptimo, y cuánto se
    acerca depende de la semilla. Eso importa para la validez del
    experimento, no solo para la calidad de la ruta. Si el optimizador
    quedara sistemáticamente más lejos del óptimo con un criterio que con
    el otro, la comparación entre minimizar kilómetros y minimizar litros
    mediría la debilidad del algoritmo en vez del efecto que se busca.

    Correr varias semillas y quedarse con la mejor reduce esa varianza, y
    al hacerlo igual para ambos criterios, la elimina como explicación
    alternativa del resultado.

    Args:
        reinicios: Número de corridas con semillas distintas. Las semillas
            se derivan de la configuración, así que el resultado sigue
            siendo reproducible.
    """
    paradas = list(paradas)
    if len(paradas) <= LIMITE_FUERZA_BRUTA:
        return fuerza_bruta(paradas, deposito, costo)

    config = config or ConfiguracionGenetica()
    base = config.semilla if config.semilla is not None else 0

    mejor_orden: list[Punto] | None = None
    mejor_costo = float("inf")

    for intento in range(max(1, reinicios)):
        variante = ConfiguracionGenetica(
            poblacion=config.poblacion,
            generaciones=config.generaciones,
            prob_mutacion=config.prob_mutacion,
            elite=config.elite,
            torneo=config.torneo,
            paciencia=config.paciencia,
            semilla=base + intento * 1000,
        )
        candidato = dos_opt(
            algoritmo_genetico(paradas, deposito, costo, variante), costo)
        c = costo(candidato)
        if c < mejor_costo:
            mejor_costo, mejor_orden = c, candidato

    return mejor_orden or list(paradas)
