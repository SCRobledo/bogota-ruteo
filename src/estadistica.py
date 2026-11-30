"""
Herramientas estadísticas para reportar el resultado con incertidumbre.
=======================================================================

Un promedio suelto no dice nada. "El ahorro es del 1,8 %" puede significar
que el efecto es robusto o que es ruido de una muestra pequeña, y la
diferencia entre ambas cosas decide si el resultado vale algo.

Este módulo existe por una razón concreta y vale la pena dejarla escrita.
En una versión temprana de este análisis, con 26 microrutas de una sola
localidad, la correlación entre el desnivel y el ahorro fue r = 0,879: un
resultado espectacular. Al ampliar a 84 microrutas de seis localidades, la
misma correlación cayó a r = 0,198. El primer número era un artefacto del
tamaño de muestra. Si se hubiera publicado, cualquiera que lo replicara lo
habría refutado.

De ahí que todo lo que este repositorio reporta venga acompañado de
intervalo de confianza, prueba de significancia y remuestreo.

Implementado sobre `statistics` y `math` de la biblioteca estándar, sin
dependencias externas, para que cualquiera pueda auditar las cuentas.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Sequence


# ---------------------------------------------------------------------------
# RESUMEN DE UNA MUESTRA
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Resumen:
    """Estadísticas descriptivas de una muestra con su intervalo."""

    n: int
    media: float
    desviacion: float
    mediana: float
    minimo: float
    maximo: float
    ic95_inferior: float
    ic95_superior: float

    def __str__(self) -> str:
        return (f"media {self.media:.3f} "
                f"[IC 95 %: {self.ic95_inferior:.3f}, {self.ic95_superior:.3f}] "
                f"(n = {self.n})")


def _t_critico_95(gl: int) -> float:
    """Valor crítico de t de Student bilateral al 95 %.

    Tabla abreviada en lugar de una dependencia de scipy: el módulo queda
    auditable y sin instalaciones. Para muestras grandes converge a 1,96.
    """
    tabla = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
             6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
             12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
             40: 2.021, 60: 2.000, 120: 1.980}
    if gl <= 0:
        return float("nan")
    if gl in tabla:
        return tabla[gl]
    claves = sorted(k for k in tabla if k <= gl)
    return tabla[claves[-1]] if claves else 12.706


def resumir(muestra: Sequence[float]) -> Resumen:
    """Describe una muestra e incluye el intervalo de confianza de su media.

    El intervalo es el clásico de t de Student: media ± t · s/√n. Supone que
    la media muestral se distribuye aproximadamente normal, lo cual es
    razonable por el teorema central del límite con las decenas de
    observaciones de este experimento, pero se complementa con el remuestreo
    bootstrap, que no hace ese supuesto.
    """
    datos = list(muestra)
    n = len(datos)
    if n == 0:
        nan = float("nan")
        return Resumen(0, nan, nan, nan, nan, nan, nan, nan)

    media = statistics.fmean(datos)
    if n == 1:
        return Resumen(1, media, 0.0, media, media, media, media, media)

    s = statistics.stdev(datos)
    margen = _t_critico_95(n - 1) * s / math.sqrt(n)

    return Resumen(
        n=n,
        media=media,
        desviacion=s,
        mediana=statistics.median(datos),
        minimo=min(datos),
        maximo=max(datos),
        ic95_inferior=media - margen,
        ic95_superior=media + margen,
    )


# ---------------------------------------------------------------------------
# PRUEBA DE LOS SIGNOS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PruebaSignos:
    """Resultado de la prueba de los signos."""

    positivos: int
    negativos: int
    nulos: int
    p_valor: float

    def __str__(self) -> str:
        return (f"{self.positivos} positivos de "
                f"{self.positivos + self.negativos} casos, p = {self.p_valor:.3g}")


def prueba_de_signos(muestra: Sequence[float]) -> PruebaSignos:
    """Contrasta si los valores tienden a ser positivos, sin suponer normalidad.

    La hipótesis nula es que optimizar por combustible no mejora nada: cada
    microruta tendría la misma probabilidad de mejorar o de empeorar, como
    lanzar una moneda. El p-valor es la probabilidad de observar al menos
    tantos casos favorables si la moneda fuera justa.

    Se elige esta prueba porque no asume forma de la distribución. Los
    ahorros no son normales —están acotados por abajo y sesgados— y una
    prueba t sobre ellos sería más cuestionable que contar signos.

    El p-valor se calcula exacto con la distribución binomial, sumando las
    colas en lugar de usar una aproximación normal.
    """
    positivos = sum(1 for x in muestra if x > 0)
    negativos = sum(1 for x in muestra if x < 0)
    nulos = sum(1 for x in muestra if x == 0)
    n = positivos + negativos

    if n == 0:
        return PruebaSignos(positivos, negativos, nulos, float("nan"))

    k = max(positivos, negativos)
    # Cola binomial: P(X >= k) con p = 0,5, por dos lados.
    cola = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    p = min(1.0, 2 * cola)

    return PruebaSignos(positivos, negativos, nulos, p)


# ---------------------------------------------------------------------------
# BOOTSTRAP
# ---------------------------------------------------------------------------

def bootstrap_media(muestra: Sequence[float], repeticiones: int = 10_000,
                    semilla: int = 42) -> tuple[float, float]:
    """Intervalo de confianza del 95 % de la media por remuestreo.

    Se construyen `repeticiones` muestras del mismo tamaño tomando elementos
    con reemplazo, se calcula la media de cada una y se toman los
    percentiles 2,5 y 97,5 de esas medias.

    No supone normalidad ni varianza conocida: solo que la muestra es
    representativa. Que este intervalo y el de t coincidan es una señal de
    que el resultado no depende del método elegido para medirlo.
    """
    datos = list(muestra)
    if len(datos) < 2:
        nan = float("nan")
        return nan, nan

    rng = random.Random(semilla)
    n = len(datos)
    medias = [statistics.fmean(rng.choices(datos, k=n))
              for _ in range(repeticiones)]
    medias.sort()

    return (medias[int(0.025 * repeticiones)],
            medias[int(0.975 * repeticiones)])


# ---------------------------------------------------------------------------
# CORRELACIÓN
# ---------------------------------------------------------------------------

def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """Coeficiente de correlación lineal de Pearson.

    Mide la fuerza de la relación lineal entre dos variables, entre −1 y 1.
    Un valor cercano a cero no significa que no haya relación: significa que
    no hay relación *lineal*.
    """
    n = len(x)
    if n < 2 or n != len(y):
        return float("nan")

    mx, my = statistics.fmean(x), statistics.fmean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))

    return num / (dx * dy) if dx and dy else float("nan")


def _rangos(valores: Sequence[float]) -> list[float]:
    """Convierte valores en rangos, promediando los empates.

    Promediar los empates es necesario para que la correlación de rangos no
    dependa del orden accidental en que llegaron los datos iguales.
    """
    indexados = sorted(range(len(valores)), key=lambda i: valores[i])
    rangos = [0.0] * len(valores)

    i = 0
    while i < len(indexados):
        j = i
        while (j + 1 < len(indexados)
               and valores[indexados[j + 1]] == valores[indexados[i]]):
            j += 1
        promedio = (i + j) / 2 + 1
        for k in range(i, j + 1):
            rangos[indexados[k]] = promedio
        i = j + 1

    return rangos


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Correlación de rangos de Spearman.

    Es la correlación de Pearson calculada sobre los rangos en lugar de los
    valores. Mide si la relación es **monótona** —si y tiende a crecer
    cuando x crece— sin exigir que sea lineal.

    Hay dos razones para preferirla aquí sobre Pearson:

    1. Es robusta a observaciones de alto apalancamiento. Un solo punto
       alejado en el eje x puede mover mucho una recta de mínimos cuadrados
       y, con ella, el valor de Pearson.
    2. No hay motivo físico para esperar que el ahorro crezca de forma
       lineal con el desnivel. Exigir linealidad a una relación que solo es
       monótona lleva a descartar efectos que sí están.

    En este proyecto la diferencia fue decisiva: sobre los mismos 36 datos,
    Pearson dio r = 0,336 (p = 0,045, no sobrevive la corrección por
    comparaciones múltiples) y Spearman dio 0,655 (p = 1e-5, la sobrevive
    con holgura). La relación estaba; la métrica equivocada la escondía.
    """
    if len(x) < 2 or len(x) != len(y):
        return float("nan")
    return pearson(_rangos(x), _rangos(y))


def p_valor_pearson(r: float, n: int) -> float:
    """Significancia bilateral de una correlación, por aproximación normal.

    Usa la transformación z de Fisher, que normaliza la distribución de r:

        z = ½·ln((1+r)/(1−r)),  error estándar = 1/√(n−3)

    Con n ≥ 10 la aproximación es adecuada. Sirve para responder la pregunta
    que importa cuando una correlación sale baja: ¿es baja *y* además
    indistinguible de cero?
    """
    if n < 4 or not -1 < r < 1:
        return float("nan")

    z = 0.5 * math.log((1 + r) / (1 - r))
    estadistico = abs(z) * math.sqrt(n - 3)
    # Cola de la normal estándar mediante la función error complementaria.
    return math.erfc(estadistico / math.sqrt(2))


def p_valor_spearman(r: float, n: int) -> float:
    """Significancia de una correlación de rangos.

    Se aplica la misma transformación de Fisher sobre el coeficiente de
    rangos. Es una aproximación —la distribución exacta de Spearman bajo la
    hipótesis nula es combinatoria— pero es la práctica estándar y es
    adecuada para n ≥ 20. Con n = 36 y p del orden de 1e-5, el margen frente
    al umbral es lo bastante amplio como para que la aproximación no cambie
    la conclusión.
    """
    return p_valor_pearson(r, n)
