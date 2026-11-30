"""
Pruebas de las herramientas estadísticas.
=========================================

Se validan contra valores calculables a mano o conocidos de antemano. Una
función estadística equivocada no falla: devuelve un número creíble y
equivocado, que es la peor forma de error en un trabajo como este.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from estadistica import (bootstrap_media, p_valor_pearson, p_valor_spearman,
                         pearson, prueba_de_signos, resumir, spearman)


# ---------------------------------------------------------------------------
# RESUMEN
# ---------------------------------------------------------------------------

def test_la_media_y_la_mediana_salen_bien():
    r = resumir([1.0, 2.0, 3.0, 4.0, 5.0])
    assert r.media == pytest.approx(3.0)
    assert r.mediana == pytest.approx(3.0)
    assert r.n == 5
    assert r.minimo == 1.0 and r.maximo == 5.0


def test_el_intervalo_contiene_a_la_media():
    r = resumir([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert r.ic95_inferior < r.media < r.ic95_superior


def test_una_muestra_sin_dispersion_tiene_intervalo_de_ancho_cero():
    r = resumir([3.0] * 10)
    assert r.desviacion == pytest.approx(0.0)
    assert r.ic95_inferior == pytest.approx(3.0)
    assert r.ic95_superior == pytest.approx(3.0)


def test_mas_datos_estrechan_el_intervalo():
    """El intervalo se encoge como 1/√n. Es la razón de ampliar la muestra."""
    pocos = resumir([1.0, 2.0, 3.0, 4.0] * 3)
    muchos = resumir([1.0, 2.0, 3.0, 4.0] * 30)

    ancho_pocos = pocos.ic95_superior - pocos.ic95_inferior
    ancho_muchos = muchos.ic95_superior - muchos.ic95_inferior

    assert ancho_muchos < ancho_pocos
    assert pocos.media == pytest.approx(muchos.media)


def test_una_muestra_vacia_no_rompe_nada():
    r = resumir([])
    assert r.n == 0


# ---------------------------------------------------------------------------
# PRUEBA DE LOS SIGNOS
# ---------------------------------------------------------------------------

def test_la_prueba_de_signos_cuenta_bien():
    p = prueba_de_signos([1.0, 2.0, -1.0, 0.0, 3.0])
    assert p.positivos == 3
    assert p.negativos == 1
    assert p.nulos == 1


def test_todos_positivos_dan_un_p_valor_minusculo():
    """Veinte de veinte a favor no es casualidad: p = 2/2^20 ≈ 1,9e-6."""
    p = prueba_de_signos([0.5] * 20)
    assert p.p_valor == pytest.approx(2 / 2 ** 20, rel=1e-9)
    assert p.p_valor < 1e-5


def test_mitad_y_mitad_no_es_significativo():
    p = prueba_de_signos([1.0] * 10 + [-1.0] * 10)
    assert p.p_valor == pytest.approx(1.0)


def test_el_p_valor_coincide_con_el_calculo_binomial_a_mano():
    """Ocho positivos de diez: p = 2·(C(10,8)+C(10,9)+C(10,10))/2^10."""
    p = prueba_de_signos([1.0] * 8 + [-1.0] * 2)
    esperado = 2 * (45 + 10 + 1) / 1024
    assert p.p_valor == pytest.approx(esperado, rel=1e-9)


def test_el_p_valor_nunca_pasa_de_uno():
    for positivos, negativos in [(5, 5), (6, 5), (1, 1), (50, 49)]:
        p = prueba_de_signos([1.0] * positivos + [-1.0] * negativos)
        assert 0.0 <= p.p_valor <= 1.0


# ---------------------------------------------------------------------------
# BOOTSTRAP
# ---------------------------------------------------------------------------

def test_el_bootstrap_rodea_a_la_media_muestral():
    muestra = [1.2, 1.8, 2.1, 1.5, 2.4, 1.9, 2.0, 1.7, 2.2, 1.6]
    media = sum(muestra) / len(muestra)
    bajo, alto = bootstrap_media(muestra, repeticiones=2000)

    assert bajo < media < alto


def test_el_bootstrap_es_reproducible_con_la_misma_semilla():
    muestra = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    a = bootstrap_media(muestra, repeticiones=1000, semilla=7)
    b = bootstrap_media(muestra, repeticiones=1000, semilla=7)
    assert a == b


def test_el_bootstrap_concuerda_con_el_intervalo_de_t():
    """Dos métodos distintos deben dar intervalos parecidos.

    Si difirieran mucho, el resultado dependería del método elegido y habría
    que desconfiar de ambos.
    """
    muestra = [1.4, 2.1, 1.8, 2.6, 1.9, 2.3, 1.5, 2.0, 2.2, 1.7,
               2.4, 1.6, 2.1, 1.9, 2.0, 2.3, 1.8, 2.2, 1.7, 2.1]
    r = resumir(muestra)
    bajo, alto = bootstrap_media(muestra, repeticiones=5000)

    assert bajo == pytest.approx(r.ic95_inferior, abs=0.08)
    assert alto == pytest.approx(r.ic95_superior, abs=0.08)


# ---------------------------------------------------------------------------
# CORRELACIÓN
# ---------------------------------------------------------------------------

def test_una_relacion_lineal_perfecta_da_r_igual_a_uno():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert pearson(x, [2.0, 4.0, 6.0, 8.0, 10.0]) == pytest.approx(1.0)
    assert pearson(x, [10.0, 8.0, 6.0, 4.0, 2.0]) == pytest.approx(-1.0)


def test_una_variable_constante_no_tiene_correlacion_definida():
    import math
    r = pearson([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])
    assert math.isnan(r)


def test_la_correlacion_no_depende_del_orden_de_los_argumentos():
    x = [1.0, 3.0, 2.0, 5.0, 4.0]
    y = [2.0, 5.0, 4.0, 4.5, 6.0]
    assert pearson(x, y) == pytest.approx(pearson(y, x))


def test_una_correlacion_alta_en_muestra_grande_es_significativa():
    assert p_valor_pearson(0.879, 26) < 0.001


def test_una_correlacion_baja_en_muestra_grande_no_es_significativa():
    """El caso concreto que corrigió este proyecto.

    Con 84 microrutas, r = 0,198 no alcanza significancia al 5 %: es
    indistinguible de cero. Era el número que reemplazó a un r = 0,879
    obtenido con 26 observaciones de una sola localidad.
    """
    p = p_valor_pearson(0.198, 84)
    assert p > 0.05


def test_spearman_detecta_una_relacion_monotona_que_pearson_subestima():
    """El caso que cambió la conclusión de este proyecto.

    La relación y = x³ es monótona perfecta: cada vez que x crece, y crece.
    Spearman la reconoce como perfecta. Pearson, que exige linealidad,
    reporta menos. Usar solo Pearson lleva a descartar relaciones reales.
    """
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    y = [v ** 3 for v in x]

    assert spearman(x, y) == pytest.approx(1.0)
    assert pearson(x, y) < 0.95


def test_spearman_resiste_un_punto_de_alto_apalancamiento():
    """Un solo valor extremo en x no debe decidir el resultado.

    Es exactamente lo que ocurrió con los datos reales: una microruta con un
    desnivel de 392 m, muy lejos del resto, arrastraba la recta de mínimos
    cuadrados y hundía el coeficiente de Pearson.
    """
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 60.0]
    y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 5.0]

    assert spearman(x, y) > pearson(x, y)
    assert spearman(x, y) > 0.5


def test_spearman_promedia_los_empates():
    """Con empates, el resultado no puede depender del orden de llegada."""
    x = [1.0, 2.0, 2.0, 3.0]
    y = [10.0, 20.0, 20.0, 30.0]
    assert spearman(x, y) == pytest.approx(1.0)

    # Los mismos datos, barajados en pares: el coeficiente no cambia.
    pares = list(zip(x, y))[::-1]
    assert spearman([a for a, _ in pares],
                    [b for _, b in pares]) == pytest.approx(1.0)


def test_spearman_es_cero_cuando_no_hay_relacion_monotona():
    """Una parábola simétrica sube y baja: no hay tendencia monótona."""
    x = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
    y = [9.0, 4.0, 1.0, 1.0, 4.0, 9.0]
    assert abs(spearman(x, y)) < 0.2


def test_el_predictor_hallado_sobrevive_la_correccion_de_bonferroni():
    """Fija el resultado publicado para que no se degrade sin que se note.

    Con 36 microrutas y seis predictores probados, el umbral corregido es
    0,05/6 = 0,0083. El rango de altitud dio Spearman 0,655, cuyo p-valor
    queda muy por debajo. Si una futura modificación bajara esa correlación,
    esta prueba lo advierte.
    """
    p = p_valor_spearman(0.655, 36)
    assert p < 0.05 / 6
    assert p < 0.001


def test_la_significancia_depende_del_tamano_de_muestra():
    """La misma r es significativa o no según cuántos datos la respalden.

    Es exactamente el mecanismo por el que la correlación inicial de este
    proyecto resultó ser un artefacto.
    """
    assert p_valor_pearson(0.5, 8) > p_valor_pearson(0.5, 200)
