"""
Pruebas de la carga de datos y la reproyección de coordenadas.
==============================================================

Un error aquí no haría fallar nada: produciría coordenadas plausibles pero
desplazadas, y todo el experimento correría sobre una ciudad ficticia dando
resultados de aspecto razonable. Es el tipo de error más peligroso del
proyecto, así que se verifica contra referencias externas.
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from datos import (DONA_JUANA, LOCALIDADES, cargar_altitudes,
                   cargar_contenedores, codigo_de, mercator_a_geograficas,
                   resumen_cobertura)
from modelo import distancia_km


# ---------------------------------------------------------------------------
# REPROYECCIÓN
# ---------------------------------------------------------------------------

def test_el_origen_de_mercator_es_el_cruce_del_ecuador_y_greenwich():
    lat, lon = mercator_a_geograficas(0.0, 0.0)
    assert lat == pytest.approx(0.0, abs=1e-9)
    assert lon == pytest.approx(0.0, abs=1e-9)


def test_el_extremo_de_mercator_corresponde_a_180_grados():
    """El radio de la proyección equivale a media vuelta al planeta."""
    _, lon = mercator_a_geograficas(20_037_508.342_789_244, 0.0)
    assert lon == pytest.approx(180.0, abs=1e-6)


def test_una_coordenada_conocida_de_bogota_se_reproyecta_bien():
    """Verificación contra la definición estándar de Web Mercator.

    La Plaza de Bolívar está en 4,5981° N, 74,0758° O. Aplicando la fórmula
    directa publicada de EPSG:3857

        x = lon/180 · R
        y = R/π · ln(tan(π/4 + lat/2))

    esas coordenadas son (−8.246.080,3 · 512.408,5). La función bajo prueba
    implementa la transformación inversa, así que debe devolver el punto de
    partida. La comparación es contra la fórmula publicada, no contra la
    propia implementación.
    """
    lat, lon = mercator_a_geograficas(-8_246_080.3, 512_408.5)
    assert lat == pytest.approx(4.5981, abs=1e-4)
    assert lon == pytest.approx(-74.0758, abs=1e-4)


def test_la_reproyeccion_deshace_exactamente_la_formula_directa():
    """Ida y vuelta sobre varios puntos de la ciudad, sin pérdida apreciable."""
    def directa(lat: float, lon: float) -> tuple[float, float]:
        radio = 20_037_508.342_789_244
        x = lon / 180.0 * radio
        y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) / math.pi * radio
        return x, y

    for lat0, lon0 in [(4.4917, -74.1472), (4.5981, -74.0758),
                       (4.7500, -74.0300), (4.6000, -74.2000)]:
        lat1, lon1 = mercator_a_geograficas(*directa(lat0, lon0))
        assert lat1 == pytest.approx(lat0, abs=1e-9)
        assert lon1 == pytest.approx(lon0, abs=1e-9)


def test_la_reproyeccion_conserva_el_orden_norte_sur():
    """Más y en Mercator tiene que significar más al norte."""
    sur, _ = mercator_a_geograficas(-8_250_000.0, 495_000.0)
    norte, _ = mercator_a_geograficas(-8_250_000.0, 530_000.0)
    assert norte > sur


def test_todos_los_contenedores_caen_dentro_de_bogota():
    """Control de cordura sobre los datos ya reproyectados.

    Bogotá urbana está entre 4,45 y 4,84 de latitud y entre −74,25 y −74,00
    de longitud. Un contenedor fuera de ese rectángulo indica un error de
    reproyección o un dato corrupto, no un contenedor lejano.
    """
    puntos = cargar_contenedores("Ciudad Bolívar")
    assert puntos, "no se cargó ningún contenedor"

    for p in puntos:
        assert 4.40 < p.lat < 4.90, f"{p.id} fuera de rango en latitud"
        assert -74.30 < p.lon < -73.95, f"{p.id} fuera de rango en longitud"


# ---------------------------------------------------------------------------
# ALTITUDES
# ---------------------------------------------------------------------------

def test_las_altitudes_son_plausibles_para_la_sabana_de_bogota():
    """La sabana está entre 2.400 y 3.200 m. Fuera de ahí, algo está mal."""
    altitudes = cargar_altitudes()
    assert len(altitudes) > 1000

    for valor in altitudes.values():
        assert 2400 < valor < 3300


def test_todo_contenedor_cargado_trae_altitud_conocida():
    """El modo por defecto descarta los que no la tienen, no los inventa."""
    for p in cargar_contenedores("Usme"):
        assert not math.isnan(p.alt_m)
        assert p.alt_m > 0


def test_los_contenedores_sin_altitud_se_pueden_incluir_a_proposito():
    """La exclusión es una decisión explícita, no un efecto colateral."""
    con = cargar_contenedores("Tunjuelito", solo_con_altitud=True)
    sin = cargar_contenedores("Tunjuelito", solo_con_altitud=False)

    assert len(sin) > len(con)
    assert any(math.isnan(p.alt_m) for p in sin)


# ---------------------------------------------------------------------------
# FILTROS
# ---------------------------------------------------------------------------

def test_los_contenedores_de_aprovechables_se_excluyen_por_defecto():
    """Los recoge otro operador, con otra flota y otro destino."""
    normales = cargar_contenedores("Ciudad Bolívar")
    assert all(not p.aprovechable for p in normales)

    todos = cargar_contenedores("Ciudad Bolívar", incluir_aprovechables=True)
    assert len(todos) > len(normales)


def test_el_filtro_por_localidad_separa_de_verdad():
    """Dos localidades distintas no comparten contenedores."""
    a = {p.id for p in cargar_contenedores("Usme")}
    b = {p.id for p in cargar_contenedores("Chapinero")}

    assert a and b
    assert not (a & b)


def test_el_nombre_de_la_localidad_tolera_tildes_y_mayusculas():
    assert codigo_de("Ciudad Bolívar") == codigo_de("ciudad bolivar")
    assert codigo_de("USAQUÉN") == codigo_de("usaquen")


def test_una_localidad_inexistente_falla_de_inmediato():
    """Mejor un error claro que un conjunto vacío interpretado como dato."""
    with pytest.raises(ValueError, match="Localidad desconocida"):
        cargar_contenedores("Medellín")


def test_los_veinte_codigos_de_localidad_estan_completos():
    assert len(LOCALIDADES) == 20
    assert LOCALIDADES["19"] == "Ciudad Bolívar"


# ---------------------------------------------------------------------------
# REPRODUCIBILIDAD
# ---------------------------------------------------------------------------

def test_dos_cargas_devuelven_exactamente_la_misma_lista():
    """Sin orden estable, las microrutas cambiarían entre corridas."""
    a = cargar_contenedores("San Cristóbal")
    b = cargar_contenedores("San Cristóbal")

    assert [p.id for p in a] == [p.id for p in b]
    assert [p.lat for p in a] == [p.lat for p in b]


def test_el_resumen_de_cobertura_no_inventa_contenedores():
    """Los que tienen altitud nunca pueden ser más que el total."""
    for localidad, fila in resumen_cobertura().items():
        assert 0 <= fila["con_altitud"] <= fila["total"], localidad


# ---------------------------------------------------------------------------
# EL DEPÓSITO
# ---------------------------------------------------------------------------

def test_dona_juana_esta_donde_debe_y_a_la_altura_que_debe():
    assert 4.45 < DONA_JUANA.lat < 4.55
    assert -74.20 < DONA_JUANA.lon < -74.10
    assert DONA_JUANA.alt_m == pytest.approx(2840.0)


def test_dona_juana_esta_por_encima_de_casi_todos_los_contenedores():
    """El 99,6 %, no el 100 %: cinco contenedores de los cerros orientales
    están más altos que el relleno, y el relato del proyecto lo dice así.
    """
    puntos: list = []
    for loc in ["Ciudad Bolívar", "Rafael Uribe Uribe", "Usaquén",
                "San Cristóbal", "Usme", "Chapinero"]:
        puntos.extend(cargar_contenedores(loc))

    debajo = sum(1 for p in puntos if p.alt_m < DONA_JUANA.alt_m)
    fraccion = debajo / len(puntos)

    assert fraccion > 0.99
    assert fraccion < 1.0, "si fueran todos, el README debería decir 100 %"


def test_los_contenedores_estan_a_una_distancia_razonable_del_relleno():
    """Entre 2 y 40 km. Un error de reproyección daría cientos o miles."""
    for p in cargar_contenedores("Ciudad Bolívar")[:50]:
        assert 1.0 < distancia_km(DONA_JUANA, p) < 40.0
