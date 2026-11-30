"""
Pruebas del modelo físico.
==========================

No comprueban que el código corra, sino que el modelo se comporte como la
física exige. Si alguna de estas pruebas falla, el modelo está mal, aunque
el programa no lance ningún error.
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from modelo import (Camion, Punto, Residuo, consumo_tramo, distancia_km,
                    distancia_ruta, evaluar_ruta, litros_tramo)

# Dos puntos a la misma altura, separados horizontalmente.
LLANO_A = Punto(lat=4.60, lon=-74.10, alt_m=2600.0, capacidad_l=2400.0)
LLANO_B = Punto(lat=4.61, lon=-74.10, alt_m=2600.0, capacidad_l=2400.0)
# El mismo punto B, pero 100 m más alto.
ALTO_B = Punto(lat=4.61, lon=-74.10, alt_m=2700.0, capacidad_l=2400.0)


# ---------------------------------------------------------------------------
# DISTANCIA
# ---------------------------------------------------------------------------

def test_distancia_de_un_punto_a_si_mismo_es_cero():
    assert distancia_km(LLANO_A, LLANO_A) == pytest.approx(0.0)


def test_distancia_es_simetrica():
    assert distancia_km(LLANO_A, LLANO_B) == pytest.approx(
        distancia_km(LLANO_B, LLANO_A))


def test_un_grado_de_latitud_mide_unos_111_km():
    """Control externo de la fórmula de Haversine.

    Un grado de latitud equivale a unos 111,2 km en cualquier meridiano.
    Si la implementación estuviera mal —radio equivocado, grados sin
    convertir a radianes— esta prueba lo detecta.
    """
    norte = Punto(lat=5.60, lon=-74.10, alt_m=2600.0)
    assert distancia_km(LLANO_A, norte) == pytest.approx(111.2, abs=0.5)


def test_el_factor_vial_alarga_la_distancia():
    camion = Camion(factor_vial=1.35)
    recta = distancia_km(LLANO_A, LLANO_B)
    por_calles = distancia_km(LLANO_A, LLANO_B, camion)
    assert por_calles == pytest.approx(recta * 1.35)


# ---------------------------------------------------------------------------
# CONSUMO: COMPORTAMIENTO FÍSICO
# ---------------------------------------------------------------------------

def test_subir_consume_mas_que_ir_en_llano():
    """La pendiente debe encarecer el tramo. Es la premisa del proyecto."""
    camion = Camion()
    llano = litros_tramo(LLANO_A, LLANO_B, 15_000, camion)
    cuesta = litros_tramo(LLANO_A, ALTO_B, 15_000, camion)
    assert cuesta > llano


def test_bajar_cuesta_lo_mismo_que_el_llano():
    """Bajar no devuelve energía: el freno disipa la energía potencial.

    El modelo no acredita las bajadas. Un modelo que lo hiciera predeciría
    consumos negativos en rutas descendentes, lo que no ocurre en un
    camión diésel sin recuperación de energía.
    """
    camion = Camion()
    bajada = litros_tramo(ALTO_B, LLANO_A, 15_000, camion)
    llano = litros_tramo(LLANO_B, LLANO_A, 15_000, camion)
    assert bajada == pytest.approx(llano)


def test_los_terminos_de_masa_crecen_de_forma_proporcional_a_la_masa():
    """Rodadura, gravedad e inercia son lineales en la masa.

    Duplicar la masa debe duplicar exactamente esos tres términos. Es la
    propiedad que hace que el orden de recolección importe.
    """
    camion = Camion()
    uno = consumo_tramo(LLANO_A, ALTO_B, 10_000, camion)
    doble = consumo_tramo(LLANO_A, ALTO_B, 20_000, camion)

    assert doble.rodadura == pytest.approx(2 * uno.rodadura)
    assert doble.gravedad == pytest.approx(2 * uno.gravedad)
    assert doble.inercia == pytest.approx(2 * uno.inercia)


def test_el_termino_aerodinamico_no_depende_de_la_masa():
    """La resistencia del aire depende de la velocidad, no del peso.

    Si este término escalara con la masa, estaría mal planteado y
    contaminaría la comparación entre órdenes de recolección.
    """
    camion = Camion()
    liviano = consumo_tramo(LLANO_A, LLANO_B, 10_000, camion)
    cargado = consumo_tramo(LLANO_A, LLANO_B, 20_000, camion)

    assert cargado.aerodinamica == pytest.approx(liviano.aerodinamica)


def test_arrancar_desde_una_parada_cuesta_mas_que_venir_en_marcha():
    """El término de inercia solo se paga si el camión estaba detenido."""
    camion = Camion()
    detenido = consumo_tramo(LLANO_A, LLANO_B, 15_000, camion,
                             arranca_detenido=True)
    en_marcha = consumo_tramo(LLANO_A, LLANO_B, 15_000, camion,
                              arranca_detenido=False)

    assert en_marcha.inercia == pytest.approx(0.0)
    assert detenido.total > en_marcha.total


def test_el_consumo_no_es_negativo_nunca():
    camion = Camion()
    for origen, destino in [(LLANO_A, LLANO_B), (LLANO_A, ALTO_B),
                            (ALTO_B, LLANO_A), (LLANO_A, LLANO_A)]:
        assert litros_tramo(origen, destino, 15_000, camion) >= 0.0


def test_el_modelo_subestima_el_consumo_real_y_eso_esta_documentado():
    """Fija por escrito el alcance del modelo, en lugar de disimularlo.

    Un recolector real consume del orden de 40 a 60 L/100 km. El modelo
    calcula solo la energía de tracción, así que da bastante menos: faltan
    el hidráulico de compactación, el arranque en frío, el conductor y la
    caída de eficiencia del motor a carga parcial.

    La prueba exige dos cosas a la vez. Que el valor sea menor que el
    consumo real reportado, porque el modelo es parcial por construcción. Y
    que no sea absurdamente menor, porque un error de un factor de diez en
    algún parámetro también produciría un número pequeño. Entre 5 y 25
    L/100 km es la banda compatible con "tracción únicamente".

    Si alguien recalibra el modelo para igualar el consumo real, esta
    prueba falla y lo obliga a justificar el cambio.
    """
    camion = Camion()
    a = Punto(lat=4.60, lon=-74.10, alt_m=2600.0)
    b = Punto(lat=4.60, lon=-73.20, alt_m=2600.0)      # ~100 km al este
    km = distancia_km(a, b, camion)
    litros_por_100km = litros_tramo(a, b, 15_000, camion) / km * 100

    assert 5.0 < litros_por_100km < 25.0
    assert litros_por_100km < 40.0, "el modelo no pretende igualar la factura"


def test_el_trabajo_contra_la_gravedad_coincide_con_el_calculo_a_mano():
    """Verificación numérica independiente del término gravitatorio.

    Subir 15.000 kg cien metros requiere m·g·h = 15000 · 9,81 · 100 =
    14,715 MJ. Con 35,8 MJ/L al 35 % de eficiencia hay 12,53 MJ útiles por
    litro, luego son 1,174 L. Este número se calcula a mano, sin el código,
    y el modelo tiene que reproducirlo.
    """
    camion = Camion()
    abajo = Punto(lat=4.60, lon=-74.10, alt_m=2600.0)
    arriba = Punto(lat=4.60, lon=-74.10, alt_m=2700.0)   # mismo sitio, +100 m

    c = consumo_tramo(abajo, arriba, 15_000, camion, arranca_detenido=False)

    esperado = 15_000 * 9.81 * 100 / 1e6 / (35.8 * 0.35)
    assert c.gravedad == pytest.approx(esperado, rel=1e-9)
    assert c.gravedad == pytest.approx(1.174, abs=0.01)


# ---------------------------------------------------------------------------
# RESIDUO
# ---------------------------------------------------------------------------

def test_la_masa_del_residuo_sale_de_capacidad_densidad_y_llenado():
    residuo = Residuo(densidad_kg_m3=180.0, llenado=0.75)
    # 2400 L = 2,4 m³ · 180 kg/m³ · 0,75 = 324 kg
    assert residuo.masa_de(2400.0) == pytest.approx(324.0)


def test_un_contenedor_vacio_no_aporta_masa():
    assert Residuo().masa_de(0.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# RUTA COMPLETA
# ---------------------------------------------------------------------------

def test_la_ruta_acumula_la_carga_de_todos_los_contenedores():
    deposito = Punto(lat=4.49, lon=-74.14, alt_m=2840.0)
    paradas = [LLANO_A, LLANO_B, ALTO_B]
    resultado = evaluar_ruta(paradas, deposito)

    esperada = sum(Residuo().masa_de(p.capacidad_l) for p in paradas)
    assert resultado.carga_final_kg == pytest.approx(esperada)


def test_el_total_es_exactamente_la_suma_de_los_cinco_terminos():
    """Ningún litro aparece ni desaparece en el camino."""
    deposito = Punto(lat=4.49, lon=-74.14, alt_m=2840.0)
    r = evaluar_ruta([LLANO_A, ALTO_B], deposito)

    suma = (r.litros_rodadura + r.litros_gravedad + r.litros_inercia
            + r.litros_aerodinamica + r.litros_ralenti)

    assert r.litros == pytest.approx(suma)
    assert 0.0 < r.fraccion_gravedad < 1.0
    assert 0.0 < r.fraccion_optimizable < 1.0


def test_el_ralenti_depende_del_numero_de_contenedores_y_no_del_orden():
    """El tiempo de servicio es un costo fijo del conjunto de paradas.

    Entra en el total porque es consumo real, pero es el mismo en cualquier
    secuencia, así que diluye el porcentaje de ahorro sin que el
    optimizador pueda hacer nada al respecto. Decirlo es parte de reportar
    el ahorro con honestidad.
    """
    deposito = Punto(lat=4.49, lon=-74.14, alt_m=2840.0)
    camion = Camion()

    ida = evaluar_ruta([LLANO_A, ALTO_B], deposito)
    vuelta = evaluar_ruta([ALTO_B, LLANO_A], deposito)

    assert ida.litros_ralenti == pytest.approx(vuelta.litros_ralenti)
    assert ida.litros_ralenti == pytest.approx(
        2 * camion.litros_por_contenedor_ralenti)


def test_el_orden_de_las_paradas_cambia_el_consumo_pero_no_la_distancia():
    """Este es el hallazgo que el repositorio pone a prueba.

    Dos órdenes de las mismas paradas pueden recorrer la misma distancia y
    gastar distinto combustible, porque el camión sube con pesos distintos
    según cuándo recoja cada contenedor. Si esta prueba fallara, no habría
    nada que optimizar más allá de la distancia.
    """
    deposito = Punto(lat=4.55, lon=-74.15, alt_m=2600.0)
    bajo = Punto(lat=4.56, lon=-74.15, alt_m=2600.0, capacidad_l=3200.0)
    alto = Punto(lat=4.57, lon=-74.15, alt_m=2750.0, capacidad_l=3200.0)

    ida = [bajo, alto]
    vuelta = [alto, bajo]

    # Puntos alineados: los dos órdenes recorren el mismo circuito.
    assert distancia_ruta(ida, deposito) == pytest.approx(
        distancia_ruta(vuelta, deposito), rel=1e-9)

    assert evaluar_ruta(ida, deposito).litros != pytest.approx(
        evaluar_ruta(vuelta, deposito).litros)


def test_una_ruta_sin_paradas_solo_cuesta_ir_y_volver():
    deposito = Punto(lat=4.49, lon=-74.14, alt_m=2840.0)
    r = evaluar_ruta([], deposito)
    assert r.distancia_km == pytest.approx(0.0)
    assert r.litros == pytest.approx(0.0)
    assert r.carga_final_kg == pytest.approx(0.0)


def test_la_distancia_de_la_ruta_coincide_con_la_suma_de_sus_tramos():
    deposito = Punto(lat=4.49, lon=-74.14, alt_m=2840.0)
    paradas = [LLANO_A, ALTO_B, LLANO_B]
    camion = Camion()

    manual = (distancia_km(deposito, paradas[0], camion)
              + distancia_km(paradas[0], paradas[1], camion)
              + distancia_km(paradas[1], paradas[2], camion)
              + distancia_km(paradas[2], deposito, camion))

    assert distancia_ruta(paradas, deposito, camion) == pytest.approx(manual)
    assert evaluar_ruta(paradas, deposito).distancia_km == pytest.approx(manual)


def test_con_el_deposito_arriba_conviene_terminar_la_ruta_alto():
    """Fija la estrategia correcta para la geografía de Bogotá.

    La intuición común —recoger primero los contenedores altos y bajar
    cargado— vale cuando el depósito está abajo. Con el relleno en la cima,
    se invierte: conviene terminar lo más alto posible, porque el ascenso
    final al relleno es el único tramo que se recorre con la carga completa.

    Terminar abajo obliga a subir los 240 m enteros con el camión lleno;
    terminar arriba deja solo 140 m de ese ascenso caro.

    El experimento lo confirma sobre datos reales: en 27 de 36 microrutas la
    ruta óptima en combustible termina más alto que la óptima en distancia.
    """
    relleno = Punto(lat=4.4917, lon=-74.1472, alt_m=2840.0)
    bajo = Punto(lat=4.57, lon=-74.15, alt_m=2600.0, capacidad_l=2400.0)
    alto = Punto(lat=4.58, lon=-74.15, alt_m=2700.0, capacidad_l=2400.0)

    termina_arriba = evaluar_ruta([bajo, alto], relleno)
    termina_abajo = evaluar_ruta([alto, bajo], relleno)

    assert termina_arriba.distancia_km == pytest.approx(
        termina_abajo.distancia_km, rel=1e-9), "el ejemplo exige igual distancia"
    assert termina_arriba.litros < termina_abajo.litros


def test_el_camion_asciende_cargado_hacia_dona_juana():
    """Comprobación del caso real, que contradice la intuición inicial.

    Doña Juana está a 2.840 m. Los contenedores de las localidades del sur
    están por debajo. Por lo tanto el tramo de regreso —el único que el
    camión hace con la carga completa— es siempre de ascenso. Ese tramo es
    el que domina el término gravitatorio.
    """
    dona_juana = Punto(lat=4.4917, lon=-74.1472, alt_m=2840.0)
    contenedor = Punto(lat=4.58, lon=-74.17, alt_m=2660.0, capacidad_l=2400.0)

    camion, residuo = Camion(), Residuo()
    masa_cargado = camion.tara_kg + residuo.masa_de(contenedor.capacidad_l)

    subida = litros_tramo(contenedor, dona_juana, masa_cargado, camion)
    bajada = litros_tramo(dona_juana, contenedor, camion.tara_kg, camion)

    assert dona_juana.alt_m > contenedor.alt_m
    assert subida > bajada
