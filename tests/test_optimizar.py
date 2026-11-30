"""
Pruebas de los algoritmos de ordenamiento.
==========================================

La pregunta que estas pruebas responden no es "¿corre el algoritmo?" sino
"¿encuentra la respuesta correcta?". Con pocas paradas la fuerza bruta da el
óptimo global, así que se puede comprobar al genético contra la verdad en
lugar de contra sí mismo.
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from modelo import Camion, Punto, Residuo, distancia_ruta, evaluar_ruta
from optimizar import (ConfiguracionGenetica, algoritmo_genetico, cruce_ox,
                       dos_opt, fuerza_bruta, mutar, optimizar,
                       vecino_mas_cercano)

DEPOSITO = Punto(lat=4.4917, lon=-74.1472, alt_m=2840.0, id="RSDJ")


def paradas_sinteticas(n: int, semilla: int = 7) -> list[Punto]:
    """Genera n contenedores con coordenadas y altitudes plausibles del sur.

    El rectángulo cubre aproximadamente Ciudad Bolívar, y las altitudes caen
    en el rango real observado allí: entre 2.550 y 2.780 m, todas por debajo
    de Doña Juana.
    """
    rng = random.Random(semilla)
    return [
        Punto(
            lat=rng.uniform(4.52, 4.60),
            lon=rng.uniform(-74.20, -74.14),
            alt_m=rng.uniform(2550.0, 2780.0),
            id=f"C{i:03d}",
            capacidad_l=rng.choice([1000.0, 2400.0, 3200.0]),
        )
        for i in range(n)
    ]


def costo_litros(paradas):
    return evaluar_ruta(list(paradas), DEPOSITO).litros


def costo_km(paradas):
    return distancia_ruta(list(paradas), DEPOSITO, Camion())


# ---------------------------------------------------------------------------
# INVARIANTES: TODA RUTA DEBE SER UNA PERMUTACIÓN VÁLIDA
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("algoritmo", [
    lambda p: vecino_mas_cercano(p, DEPOSITO, costo_litros),
    lambda p: algoritmo_genetico(p, DEPOSITO, costo_litros),
    lambda p: optimizar(p, DEPOSITO, costo_litros),
])
def test_toda_ruta_visita_cada_parada_exactamente_una_vez(algoritmo):
    """El error más fácil de cometer en TSP y el más caro de no detectar.

    Una ruta que repite un contenedor y se salta otro puede verse más barata
    y ser inservible. Se comprueba por identidad de objeto, no por igualdad
    de coordenadas, para que dos contenedores en la misma esquina no
    enmascaren una duplicación.
    """
    paradas = paradas_sinteticas(14)
    ruta = algoritmo(paradas)

    assert len(ruta) == len(paradas)
    assert {id(p) for p in ruta} == {id(p) for p in paradas}


def test_el_cruce_ox_produce_una_permutacion_valida():
    paradas = paradas_sinteticas(10)
    rng = random.Random(1)
    padre, madre = list(paradas), list(paradas)
    rng.shuffle(madre)

    for _ in range(200):
        hijo = cruce_ox(padre, madre, rng)
        assert {id(p) for p in hijo} == {id(p) for p in paradas}
        assert len(hijo) == len(paradas)


def test_la_mutacion_produce_una_permutacion_valida():
    paradas = paradas_sinteticas(10)
    rng = random.Random(2)

    for _ in range(200):
        hijo = mutar(paradas, rng)
        assert {id(p) for p in hijo} == {id(p) for p in paradas}


# ---------------------------------------------------------------------------
# CALIDAD: ¿ENCUENTRA EL ÓPTIMO?
# ---------------------------------------------------------------------------

def test_el_genetico_alcanza_el_optimo_global_minimizando_combustible():
    """La prueba central del módulo.

    Con siete paradas la fuerza bruta evalúa las 720 permutaciones posibles
    y devuelve el óptimo global. Si el genético encuentra el mismo costo, es
    evidencia directa de que la búsqueda funciona. Sin esta comprobación,
    cualquier afirmación sobre el ahorro obtenido sería indemostrable.
    """
    paradas = paradas_sinteticas(7)

    exacto = costo_litros(fuerza_bruta(paradas, DEPOSITO, costo_litros))
    genetico = costo_litros(algoritmo_genetico(paradas, DEPOSITO, costo_litros))

    assert genetico == pytest.approx(exacto, rel=1e-9)


def test_el_genetico_alcanza_el_optimo_global_minimizando_distancia():
    """Lo mismo con la otra función de costo.

    Importa porque el experimento compara los dos criterios: si el
    algoritmo fuera bueno optimizando litros y malo optimizando kilómetros,
    la comparación quedaría sesgada a favor de los litros.
    """
    paradas = paradas_sinteticas(7, semilla=11)

    exacto = costo_km(fuerza_bruta(paradas, DEPOSITO, costo_km))
    genetico = costo_km(algoritmo_genetico(paradas, DEPOSITO, costo_km))

    assert genetico == pytest.approx(exacto, rel=1e-9)


@pytest.mark.parametrize("semilla", [3, 17, 29, 41, 53])
def test_el_genetico_alcanza_el_optimo_en_varias_instancias(semilla):
    """Repite la comprobación en cinco conjuntos de paradas distintos.

    Acertar una vez puede ser suerte de la semilla. Acertar en cinco
    instancias independientes, no.
    """
    paradas = paradas_sinteticas(7, semilla=semilla)

    exacto = costo_litros(fuerza_bruta(paradas, DEPOSITO, costo_litros))
    genetico = costo_litros(algoritmo_genetico(paradas, DEPOSITO, costo_litros))

    assert genetico == pytest.approx(exacto, rel=1e-9)


def test_el_genetico_nunca_es_peor_que_la_heuristica_voraz():
    """El genético parte de la solución voraz, así que no puede empeorarla.

    La élite garantiza que el mejor individuo nunca se pierda entre
    generaciones. Si esta prueba falla, el elitismo está roto.
    """
    paradas = paradas_sinteticas(20)

    voraz = costo_litros(vecino_mas_cercano(paradas, DEPOSITO, costo_litros))
    genetico = costo_litros(algoritmo_genetico(paradas, DEPOSITO, costo_litros))

    assert genetico <= voraz + 1e-9


def test_dos_opt_nunca_empeora_la_ruta():
    paradas = paradas_sinteticas(16)
    rng = random.Random(5)
    orden = list(paradas)
    rng.shuffle(orden)

    antes = costo_litros(orden)
    despues = costo_litros(dos_opt(orden, costo_litros))

    assert despues <= antes + 1e-9


# ---------------------------------------------------------------------------
# REPRODUCIBILIDAD
# ---------------------------------------------------------------------------

def test_la_misma_semilla_da_exactamente_el_mismo_resultado():
    """Sin esto, los resultados publicados no serían verificables.

    Un algoritmo estocástico cuya semilla no se fija produce un número
    distinto en cada corrida, y entonces nadie puede reproducir la cifra de
    ahorro que se reporta.
    """
    paradas = paradas_sinteticas(18)
    config = ConfiguracionGenetica(semilla=123, generaciones=80)

    a = algoritmo_genetico(paradas, DEPOSITO, costo_litros, config)
    b = algoritmo_genetico(paradas, DEPOSITO, costo_litros, config)

    assert [p.id for p in a] == [p.id for p in b]


def test_semillas_distintas_exploran_soluciones_distintas():
    """Comprobación de que la semilla realmente se usa.

    Si dos semillas dieran siempre el mismo orden, el algoritmo no sería
    aleatorio y la prueba anterior pasaría por el motivo equivocado.
    """
    paradas = paradas_sinteticas(25)
    corto = ConfiguracionGenetica(generaciones=10, paciencia=10)

    a = algoritmo_genetico(paradas, DEPOSITO, costo_litros,
                           ConfiguracionGenetica(**{**corto.__dict__, "semilla": 1}))
    b = algoritmo_genetico(paradas, DEPOSITO, costo_litros,
                           ConfiguracionGenetica(**{**corto.__dict__, "semilla": 999}))

    assert [p.id for p in a] != [p.id for p in b]


# ---------------------------------------------------------------------------
# CASOS LÍMITE
# ---------------------------------------------------------------------------

def test_la_fuerza_bruta_se_niega_a_correr_con_demasiadas_paradas():
    """Mejor un error claro que una espera de horas."""
    with pytest.raises(ValueError, match="fuerza bruta"):
        fuerza_bruta(paradas_sinteticas(15), DEPOSITO, costo_litros)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_los_algoritmos_toleran_rutas_triviales(n):
    paradas = paradas_sinteticas(n)
    assert len(optimizar(paradas, DEPOSITO, costo_litros)) == n
    assert len(algoritmo_genetico(paradas, DEPOSITO, costo_litros)) == n
    assert len(vecino_mas_cercano(paradas, DEPOSITO, costo_litros)) == n


def test_optimizar_usa_el_exacto_con_pocas_paradas_y_el_genetico_con_muchas():
    """Comprueba el despacho por tamaño sin mirar dentro de la función.

    Con nueve paradas el resultado tiene que coincidir con la fuerza bruta,
    porque `optimizar` debería estar llamándola. Con treinta, la fuerza
    bruta lanzaría error, así que si `optimizar` devuelve algo es porque
    tomó el otro camino.
    """
    pocas = paradas_sinteticas(9, semilla=31)
    exacto = costo_litros(fuerza_bruta(pocas, DEPOSITO, costo_litros))
    assert costo_litros(optimizar(pocas, DEPOSITO, costo_litros)) == pytest.approx(exacto)

    muchas = paradas_sinteticas(30, semilla=31)
    ruta = optimizar(muchas, DEPOSITO, ConfiguracionGenetica and costo_litros)
    assert len(ruta) == 30


# ---------------------------------------------------------------------------
# EL HALLAZGO, COMO PRUEBA
# ---------------------------------------------------------------------------

def test_optimizar_combustible_no_es_lo_mismo_que_optimizar_distancia():
    """Si los dos criterios dieran siempre la misma ruta, no habría proyecto.

    Esta prueba no afirma que la diferencia sea grande: afirma que existe.
    Cuánto vale esa diferencia es lo que mide el experimento, y la respuesta
    resultó ser pequeña.
    """
    paradas = paradas_sinteticas(8, semilla=19)

    ruta_km = fuerza_bruta(paradas, DEPOSITO, costo_km)
    ruta_litros = fuerza_bruta(paradas, DEPOSITO, costo_litros)

    # Cada ruta es la mejor según su propio criterio.
    assert costo_km(ruta_km) <= costo_km(ruta_litros) + 1e-9
    assert costo_litros(ruta_litros) <= costo_litros(ruta_km) + 1e-9

    # Y los dos criterios no coinciden en el mismo orden.
    assert [p.id for p in ruta_km] != [p.id for p in ruta_litros]
