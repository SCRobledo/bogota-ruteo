"""
Pruebas del agrupamiento en microrutas.
=======================================

El agrupamiento decide qué contenedores atiende cada camión. Si permitiera
sobrecargas, el experimento estaría midiendo rutas imposibles; si perdiera
contenedores, estaría midiendo sobre menos datos de los que dice.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from microrutas import agrupar_por_capacidad, construir_microrutas
from modelo import Camion, Punto, Residuo, distancia_km


def contenedores(n: int, capacidad: float = 2400.0) -> list[Punto]:
    """Rejilla regular de contenedores, con altitud creciente hacia el norte."""
    return [
        Punto(lat=4.55 + (i // 10) * 0.004,
              lon=-74.16 + (i % 10) * 0.004,
              alt_m=2600.0 + i,
              id=f"C{i:03d}",
              capacidad_l=capacidad)
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# CAPACIDAD
# ---------------------------------------------------------------------------

def test_ningun_grupo_excede_la_capacidad_del_camion():
    """La restricción dura del problema: el camión no es elástico."""
    camion, residuo = Camion(capacidad_kg=10_000.0), Residuo()
    grupos = agrupar_por_capacidad(contenedores(120), camion, residuo,
                                   max_paradas=None)

    assert grupos
    for grupo in grupos:
        carga = sum(residuo.masa_de(p.capacidad_l) for p in grupo)
        assert carga <= camion.capacidad_kg


def test_un_camion_mas_pequeno_produce_mas_grupos():
    grandes = agrupar_por_capacidad(contenedores(120),
                                    Camion(capacidad_kg=10_000.0),
                                    max_paradas=None)
    chicos = agrupar_por_capacidad(contenedores(120),
                                   Camion(capacidad_kg=4_000.0),
                                   min_paradas=1, max_paradas=None)

    assert len(chicos) > len(grandes)


def test_contenedores_mas_pesados_llenan_el_camion_antes():
    livianos = agrupar_por_capacidad(contenedores(80, 1000.0),
                                     min_paradas=1, max_paradas=None)
    pesados = agrupar_por_capacidad(contenedores(80, 3200.0),
                                    min_paradas=1, max_paradas=None)

    assert max(len(g) for g in livianos) > max(len(g) for g in pesados)


# ---------------------------------------------------------------------------
# COBERTURA
# ---------------------------------------------------------------------------

def test_ningun_contenedor_aparece_en_dos_grupos():
    grupos = agrupar_por_capacidad(contenedores(100), min_paradas=1,
                                   max_paradas=None)
    vistos = [p.id for g in grupos for p in g]
    assert len(vistos) == len(set(vistos))


def test_con_min_paradas_en_uno_no_se_pierde_ningun_contenedor():
    puntos = contenedores(100)
    grupos = agrupar_por_capacidad(puntos, min_paradas=1, max_paradas=None)

    assert sum(len(g) for g in grupos) == len(puntos)
    assert {p.id for g in grupos for p in g} == {p.id for p in puntos}


def test_el_tope_de_paradas_se_aplica_al_agrupar_y_no_recortando():
    """Es la diferencia entre acotar el cómputo y descartar datos.

    Si el tope se aplicara recortando grupos ya formados, los contenedores
    sobrantes desaparecerían del análisis sin que nadie se enterara.
    """
    puntos = contenedores(90)
    grupos = agrupar_por_capacidad(puntos, min_paradas=1, max_paradas=12)

    assert all(len(g) <= 12 for g in grupos)
    assert sum(len(g) for g in grupos) == len(puntos)


def test_los_grupos_demasiado_pequenos_se_descartan():
    """Un contenedor suelto no es una microruta."""
    grupos = agrupar_por_capacidad(contenedores(100), min_paradas=50,
                                   max_paradas=None)
    assert all(len(g) >= 50 for g in grupos)


# ---------------------------------------------------------------------------
# COHERENCIA GEOGRÁFICA
# ---------------------------------------------------------------------------

def test_los_grupos_reunen_contenedores_cercanos_entre_si():
    """Un agrupamiento que mezclara barrios lejanos no sería realista.

    Se compara la dispersión media dentro de los grupos contra la dispersión
    del conjunto completo: agrupar por cercanía tiene que reducirla
    sustancialmente.
    """
    puntos = contenedores(100)
    grupos = agrupar_por_capacidad(puntos, min_paradas=1, max_paradas=None)

    def dispersion(conjunto):
        lat = sum(p.lat for p in conjunto) / len(conjunto)
        lon = sum(p.lon for p in conjunto) / len(conjunto)
        centro = Punto(lat=lat, lon=lon, alt_m=0.0)
        return sum(distancia_km(centro, p) for p in conjunto) / len(conjunto)

    dentro = sum(dispersion(g) for g in grupos) / len(grupos)
    assert dentro < dispersion(puntos) * 0.8


# ---------------------------------------------------------------------------
# REPRODUCIBILIDAD
# ---------------------------------------------------------------------------

def test_el_agrupamiento_es_determinista():
    puntos = contenedores(60)
    a = agrupar_por_capacidad(puntos, min_paradas=1, max_paradas=None)
    b = agrupar_por_capacidad(puntos, min_paradas=1, max_paradas=None)

    assert [[p.id for p in g] for g in a] == [[p.id for p in g] for g in b]


def test_el_orden_de_entrada_no_cambia_el_resultado():
    """El agrupamiento ordena internamente, así que no depende del azar."""
    puntos = contenedores(60)
    a = agrupar_por_capacidad(puntos, min_paradas=1, max_paradas=None)
    b = agrupar_por_capacidad(list(reversed(puntos)), min_paradas=1,
                              max_paradas=None)

    assert [[p.id for p in g] for g in a] == [[p.id for p in g] for g in b]


# ---------------------------------------------------------------------------
# METADATOS DE LA MICRORUTA
# ---------------------------------------------------------------------------

def test_la_microruta_calcula_bien_su_rango_de_altitud():
    """Es el predictor que resultó significativo: tiene que estar bien."""
    micro = construir_microrutas({"Prueba": contenedores(30)},
                                 max_paradas=None)[0]

    alturas = [p.alt_m for p in micro.paradas]
    assert micro.rango_altitud_m == pytest.approx(max(alturas) - min(alturas))
    assert micro.alt_min == min(alturas)
    assert micro.alt_max == max(alturas)


def test_la_microruta_calcula_bien_su_carga():
    micro = construir_microrutas({"Prueba": contenedores(20)},
                                 max_paradas=None)[0]
    esperada = sum(Residuo().masa_de(p.capacidad_l) for p in micro.paradas)
    assert micro.carga_kg == pytest.approx(esperada)


def test_las_microrutas_se_nombran_por_localidad_e_indice():
    microrutas = construir_microrutas(
        {"Usme": contenedores(60), "Bosa": contenedores(60)},
        max_paradas=12)

    nombres = [m.nombre for m in microrutas]
    assert len(nombres) == len(set(nombres)), "nombres duplicados"
    assert any(n.startswith("Usme #") for n in nombres)
    assert any(n.startswith("Bosa #") for n in nombres)
