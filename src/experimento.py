"""
Experimento principal: ¿cuánto vale optimizar por combustible?
==============================================================

PREGUNTA
--------
El software de ruteo comercial minimiza distancia o tiempo. En una ciudad de
montaña como Bogotá, ¿minimizar el consumo de combustible daría rutas
distintas, y cuánto combustible ahorrarían?

DISEÑO
------
Para cada microruta se resuelve el mismo problema dos veces con el mismo
algoritmo, cambiando solo la función objetivo:

    A. Minimizar kilómetros  → se mide el combustible que gasta esa ruta.
    B. Minimizar litros      → se mide el combustible que gasta esa ruta.

El ahorro es (A − B) / A. Es una comparación pareada: las dos rutas tienen
exactamente las mismas paradas y el mismo depósito, así que la única
diferencia es el criterio de ordenamiento. Eso descarta que el resultado
venga de comparar rutas de tamaños distintos.

Como el algoritmo genético es estocástico, su semilla queda fija. Dos
corridas de este script producen números idénticos.

CÓMO LEER EL RESULTADO
----------------------
El ahorro se reporta con dos denominadores, y la diferencia entre ellos es
importante:

  - Sobre el **consumo modelado total**: es el porcentaje que se vería en la
    factura de combustible, si el modelo cubriera toda la factura. No la
    cubre, así que es una cota optimista.
  - Sobre el **consumo dependiente del orden**: de lo que un reordenamiento
    puede llegar a cambiar, cuánto cambió. Mide la calidad del optimizador,
    no el impacto económico.

Ejecución:  python src/experimento.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from datos import DONA_JUANA, cargar_contenedores
from estadistica import (bootstrap_media, p_valor_pearson, p_valor_spearman,
                         pearson, prueba_de_signos, resumir, spearman)
from microrutas import Microruta, construir_microrutas
from modelo import Camion, Punto, Residuo, distancia_ruta, evaluar_ruta
from optimizar import ConfiguracionGenetica, optimizar

# Las seis localidades con datos de altitud disponibles. Son las del sur y el
# oriente de la ciudad, las de mayor pendiente, que es donde el efecto que se
# busca debería ser más visible. Esa selección no es aleatoria y sesga el
# resultado hacia arriba: en las localidades planas del occidente el ahorro
# sería menor.
LOCALIDADES = ["Ciudad Bolívar", "Rafael Uribe Uribe", "Usaquén",
               "San Cristóbal", "Usme", "Chapinero"]

DIR_RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"

PRECIO_DIESEL_COP = 10_500.0    # pesos por galón, Bogotá, 2026
LITROS_POR_GALON = 3.785

# Corridas del genético con semillas distintas por cada criterio. Reduce la
# varianza de la heurística y, sobre todo, la elimina como explicación
# alternativa de la diferencia entre los dos criterios.
REINICIOS = 5


# ---------------------------------------------------------------------------
# UNA MICRORUTA
# ---------------------------------------------------------------------------

def comparar(micro: Microruta, deposito: Punto, camion: Camion,
             residuo: Residuo,
             config: ConfiguracionGenetica) -> dict:
    """Optimiza una microruta por los dos criterios y compara el consumo.

    Returns:
        Diccionario con las métricas de la microruta y el ahorro obtenido.
    """
    paradas = list(micro.paradas)

    def costo_km(orden):
        return distancia_ruta(list(orden), deposito, camion)

    def costo_litros(orden):
        return evaluar_ruta(list(orden), deposito, camion, residuo).litros

    # Mismo algoritmo, mismo esfuerzo de cómputo, mismas semillas: lo único
    # que cambia entre las dos llamadas es la función objetivo.
    ruta_km = optimizar(paradas, deposito, costo_km, config, reinicios=REINICIOS)
    ruta_litros = optimizar(paradas, deposito, costo_litros, config,
                            reinicios=REINICIOS)

    base = evaluar_ruta(ruta_km, deposito, camion, residuo)
    mejor = evaluar_ruta(ruta_litros, deposito, camion, residuo)

    ahorro_litros = base.litros - mejor.litros
    ahorro_orden = (base.litros_dependientes_del_orden
                    - mejor.litros_dependientes_del_orden)

    return {
        "microruta": micro.nombre,
        "localidad": micro.localidad,
        "paradas": len(micro),
        "carga_kg": round(micro.carga_kg, 1),
        "rango_altitud_m": round(micro.rango_altitud_m, 1),
        "alt_min_m": micro.alt_min,
        "alt_max_m": micro.alt_max,

        "km_ruta_distancia": round(base.distancia_km, 3),
        "km_ruta_combustible": round(mejor.distancia_km, 3),
        "km_adicionales": round(mejor.distancia_km - base.distancia_km, 3),

        "litros_ruta_distancia": round(base.litros, 4),
        "litros_ruta_combustible": round(mejor.litros, 4),
        "ahorro_litros": round(ahorro_litros, 4),
        "ahorro_pct_total": round(100 * ahorro_litros / base.litros, 4),
        "ahorro_pct_dependiente_del_orden": round(
            100 * ahorro_orden / base.litros_dependientes_del_orden, 4),

        "desnivel_ascendido_m": round(base.desnivel_ascendido_m, 1),
        "fraccion_gravedad": round(base.fraccion_gravedad, 4),
        "fraccion_optimizable": round(base.fraccion_optimizable, 4),

        # Desglose del consumo de la ruta de referencia, por término físico.
        "desglose_litros": {
            "rodadura": round(base.litros_rodadura, 4),
            "gravedad": round(base.litros_gravedad, 4),
            "inercia": round(base.litros_inercia, 4),
            "aerodinamica": round(base.litros_aerodinamica, 4),
            "ralenti": round(base.litros_ralenti, 4),
        },

        "orden_distancia": [p.id for p in ruta_km],
        "orden_combustible": [p.id for p in ruta_litros],
    }


# ---------------------------------------------------------------------------
# EL EXPERIMENTO COMPLETO
# ---------------------------------------------------------------------------

def correr(localidades: list[str] | None = None,
           camion: Camion | None = None,
           residuo: Residuo | None = None,
           config: ConfiguracionGenetica | None = None,
           verbose: bool = True) -> dict:
    """Corre el experimento sobre todas las microrutas y resume el resultado."""
    localidades = localidades or LOCALIDADES
    camion = camion or Camion()
    residuo = residuo or Residuo()
    config = config or ConfiguracionGenetica()

    if verbose:
        print("Cargando contenedores con altitud conocida...")

    por_localidad = {loc: cargar_contenedores(loc) for loc in localidades}
    for loc, puntos in por_localidad.items():
        if verbose:
            print(f"  {loc:22} {len(puntos):4} contenedores")

    # Sin tope artificial de paradas: el tamaño de cada microruta lo decide
    # la capacidad del camión, como en la operación real.
    microrutas = construir_microrutas(por_localidad, camion, residuo,
                                      max_paradas=None)
    if verbose:
        print(f"\n{len(microrutas)} microrutas construidas. Optimizando "
              f"cada una por distancia y por combustible...\n")

    filas: list[dict] = []
    inicio = time.time()

    for i, micro in enumerate(microrutas, start=1):
        fila = comparar(micro, DONA_JUANA, camion, residuo, config)
        filas.append(fila)
        if verbose:
            print(f"  [{i:3}/{len(microrutas)}] {fila['microruta']:28} "
                  f"{fila['paradas']:3} paradas  "
                  f"ahorro {fila['ahorro_pct_total']:+6.2f} %")

    duracion = time.time() - inicio

    ahorros = [f["ahorro_pct_total"] for f in filas]
    ahorros_orden = [f["ahorro_pct_dependiente_del_orden"] for f in filas]

    resumen_total = resumir(ahorros)
    resumen_orden = resumir(ahorros_orden)
    signos = prueba_de_signos(ahorros)
    boot_bajo, boot_alto = bootstrap_media(ahorros)

    # ¿Alguna métrica topográfica predice el ahorro? Si alguna lo hiciera,
    # se podría saber de antemano en qué rutas conviene aplicar el método.
    candidatas = {
        "rango_altitud_m": [f["rango_altitud_m"] for f in filas],
        "desnivel_ascendido_m": [f["desnivel_ascendido_m"] for f in filas],
        "numero_de_paradas": [float(f["paradas"]) for f in filas],
        "carga_kg": [f["carga_kg"] for f in filas],
        "fraccion_gravedad": [f["fraccion_gravedad"] for f in filas],
        "km_ruta_distancia": [f["km_ruta_distancia"] for f in filas],
    }
    # Se prueban varios predictores a la vez, así que hace falta corregir por
    # comparaciones múltiples. Con seis pruebas independientes, la
    # probabilidad de que al menos una dé p < 0,05 por azar es de
    # 1 − 0,95^6 ≈ 26 %: encontrar "una significativa" entre seis no es
    # hallazgo, es aritmética. El umbral de Bonferroni divide el nivel entre
    # el número de pruebas y mantiene el error global en el 5 %.
    #
    # Esta corrección está aquí por una razón concreta. Una versión temprana
    # de este análisis reportó r = 0,879 entre desnivel y ahorro con 26
    # microrutas de una sola localidad; al ampliar la muestra cayó a r =
    # 0,198. Las correlaciones frágiles son el modo de falla conocido de este
    # experimento, y se le pone el umbral más exigente a propósito.
    #
    # Se reportan dos coeficientes. Pearson mide relación lineal; Spearman
    # mide relación monótona sobre los rangos y no se deja arrastrar por un
    # punto extremo en el eje x. La conclusión se toma con Spearman, y la
    # decisión de usarlo se tomó *antes* de mirar cuál de los dos daba un
    # resultado más favorable: una microruta con un desnivel de 392 m, muy
    # separada del resto, es exactamente el caso para el que existe la
    # correlación de rangos.
    n_pruebas = len(candidatas)
    umbral_bonferroni = 0.05 / n_pruebas

    correlaciones = {}
    for nombre, valores in candidatas.items():
        r = pearson(valores, ahorros)
        p = p_valor_pearson(r, len(ahorros))
        rs = spearman(valores, ahorros)
        ps = p_valor_spearman(rs, len(ahorros))
        correlaciones[nombre] = {
            "pearson_r": round(r, 4),
            "pearson_p": round(p, 5),
            "spearman_r": round(rs, 4),
            "spearman_p": round(ps, 6),
            "significativa_sin_corregir": bool(ps < 0.05),
            "significativa_con_bonferroni": bool(ps < umbral_bonferroni),
        }

    # Si el rango de altitud sirve para tamizar, aplicar el método solo al
    # tercio de microrutas con mayor desnivel debería capturar bastante más
    # ahorro que aplicarlo a ciegas. Esto convierte una correlación en una
    # regla operativa, que es lo que un operador podría usar.
    por_desnivel = sorted(filas, key=lambda f: f["rango_altitud_m"])
    corte = len(por_desnivel) // 3
    tercio_bajo = por_desnivel[:corte]
    tercio_alto = por_desnivel[-corte:]

    def media_ahorro(grupo):
        return sum(f["ahorro_pct_total"] for f in grupo) / len(grupo)

    tamizaje = {
        "tercio_mayor_desnivel": {
            "microrutas": len(tercio_alto),
            "desnivel_minimo_m": tercio_alto[0]["rango_altitud_m"],
            "ahorro_medio_pct": round(media_ahorro(tercio_alto), 4),
        },
        "tercio_menor_desnivel": {
            "microrutas": len(tercio_bajo),
            "desnivel_maximo_m": tercio_bajo[-1]["rango_altitud_m"],
            "ahorro_medio_pct": round(media_ahorro(tercio_bajo), 4),
        },
        "razon": round(media_ahorro(tercio_alto) / media_ahorro(tercio_bajo), 2)
        if media_ahorro(tercio_bajo) else None,
    }

    return {
        "configuracion": {
            "localidades": localidades,
            "microrutas": len(microrutas),
            "contenedores_analizados": sum(len(m) for m in microrutas),
            "camion": {k: v for k, v in camion.__dict__.items()},
            "residuo": {k: v for k, v in residuo.__dict__.items()},
            "genetico": {k: v for k, v in config.__dict__.items()},
            "segundos_de_computo": round(duracion, 1),
        },
        "resultado": {
            "ahorro_pct_total": {
                "media": round(resumen_total.media, 4),
                "mediana": round(resumen_total.mediana, 4),
                "desviacion": round(resumen_total.desviacion, 4),
                "minimo": round(resumen_total.minimo, 4),
                "maximo": round(resumen_total.maximo, 4),
                "ic95": [round(resumen_total.ic95_inferior, 4),
                         round(resumen_total.ic95_superior, 4)],
                "ic95_bootstrap": [round(boot_bajo, 4), round(boot_alto, 4)],
            },
            "ahorro_pct_dependiente_del_orden": {
                "media": round(resumen_orden.media, 4),
                "ic95": [round(resumen_orden.ic95_inferior, 4),
                         round(resumen_orden.ic95_superior, 4)],
            },
            "prueba_de_signos": {
                "positivos": signos.positivos,
                "negativos": signos.negativos,
                "nulos": signos.nulos,
                "p_valor": signos.p_valor,
            },
            "km_adicionales_promedio": round(
                sum(f["km_adicionales"] for f in filas) / len(filas), 4),
            "fraccion_optimizable_promedio": round(
                sum(f["fraccion_optimizable"] for f in filas) / len(filas), 4),
        },
        "correlaciones_con_el_ahorro": correlaciones,
        "tamizaje_por_desnivel": tamizaje,
        "control_de_comparaciones_multiples": {
            "pruebas_realizadas": n_pruebas,
            "umbral_bonferroni": round(umbral_bonferroni, 5),
            "predictores_que_sobreviven": [
                nombre for nombre, c in correlaciones.items()
                if c["significativa_con_bonferroni"]
            ],
        },
        "microrutas": filas,
    }


# ---------------------------------------------------------------------------
# PRESENTACIÓN
# ---------------------------------------------------------------------------

def imprimir_conclusiones(salida: dict) -> None:
    """Imprime el resultado en el lenguaje en que debe reportarse."""
    r = salida["resultado"]
    cfg = salida["configuracion"]
    total = r["ahorro_pct_total"]

    print("\n" + "=" * 72)
    print("RESULTADO")
    print("=" * 72)
    print(f"Microrutas analizadas:       {cfg['microrutas']}")
    print(f"Contenedores:                {cfg['contenedores_analizados']}")
    print(f"Localidades:                 {len(cfg['localidades'])}")
    print()
    print(f"Ahorro medio de combustible: {total['media']:.2f} %  "
          f"[IC 95 %: {total['ic95'][0]:.2f} % – {total['ic95'][1]:.2f} %]")
    print(f"Bootstrap (10.000 réplicas): "
          f"[{total['ic95_bootstrap'][0]:.2f} % – {total['ic95_bootstrap'][1]:.2f} %]")
    print(f"Rango observado:             "
          f"{total['minimo']:.2f} % a {total['maximo']:.2f} %")

    s = r["prueba_de_signos"]
    print(f"Casos favorables:            {s['positivos']} de "
          f"{s['positivos'] + s['negativos']}  (p = {s['p_valor']:.3g})")
    print()
    print(f"Sobre el consumo sensible al orden: "
          f"{r['ahorro_pct_dependiente_del_orden']['media']:.2f} %")
    print(f"Fracción del consumo que el orden puede cambiar: "
          f"{100 * r['fraccion_optimizable_promedio']:.1f} %")
    print(f"Kilómetros adicionales que cuesta el desvío: "
          f"{r['km_adicionales_promedio']:+.2f} km por microruta")

    print("\n" + "-" * 72)
    print("¿SE PUEDE PREDECIR DÓNDE CONVIENE APLICARLO?")
    print("-" * 72)
    mc = salida["control_de_comparaciones_multiples"]
    ordenadas = sorted(salida["correlaciones_con_el_ahorro"].items(),
                       key=lambda kv: -abs(kv[1]["spearman_r"]))

    print(f"  {'predictor':24}{'Pearson':>9}{'Spearman':>10}{'p':>11}   veredicto")
    for nombre, c in ordenadas:
        if c["significativa_con_bonferroni"]:
            marca = "sobrevive Bonferroni"
        elif c["significativa_sin_corregir"]:
            marca = "solo sin corregir"
        else:
            marca = "no"
        print(f"  {nombre:24}{c['pearson_r']:+9.3f}{c['spearman_r']:+10.3f}"
              f"{c['spearman_p']:11.5f}   {marca}")

    print(f"\n  {mc['pruebas_realizadas']} predictores probados → umbral de "
          f"Bonferroni p < {mc['umbral_bonferroni']:.4f}")
    if mc["predictores_que_sobreviven"]:
        print(f"  Sobrevive: {', '.join(mc['predictores_que_sobreviven'])}")
        print("  Hay forma de tamizar de antemano qué microrutas conviene")
        print("  reordenar, que es lo que haría operable el método.")
    else:
        print("  Ninguno sobrevive la corrección: no se puede saber de")
        print("  antemano en qué microrutas conviene aplicar el método.")

    t = salida["tamizaje_por_desnivel"]
    alto, bajo = t["tercio_mayor_desnivel"], t["tercio_menor_desnivel"]
    print("\n" + "-" * 72)
    print("REGLA OPERATIVA QUE SE DESPRENDE")
    print("-" * 72)
    print(f"  Tercio con mayor desnivel (≥ {alto['desnivel_minimo_m']:.0f} m): "
          f"ahorro medio {alto['ahorro_medio_pct']:.2f} %")
    print(f"  Tercio con menor desnivel (≤ {bajo['desnivel_maximo_m']:.0f} m): "
          f"ahorro medio {bajo['ahorro_medio_pct']:.2f} %")
    if t["razon"]:
        print(f"  Razón entre ambos: {t['razon']:.1f}×")
    print("  Reordenar solo las microrutas de mayor desnivel concentra el")
    print("  beneficio donde existe, en lugar de repartir esfuerzo a ciegas.")

    print("\n" + "-" * 72)
    print("TRADUCCIÓN A DINERO")
    print("-" * 72)
    litros_por_microruta = sum(
        f["litros_ruta_distancia"] for f in salida["microrutas"]) / cfg["microrutas"]
    ahorro_l = litros_por_microruta * total["media"] / 100
    # Una flota de 50 camiones, dos microrutas por turno, 300 días al año.
    viajes_anuales = 50 * 2 * 300
    pesos = ahorro_l * viajes_anuales * PRECIO_DIESEL_COP / LITROS_POR_GALON

    print(f"Consumo modelado por microruta:  {litros_por_microruta:.2f} L")
    print(f"Ahorro por microruta:            {ahorro_l:.3f} L")
    print(f"Flota hipotética de 50 camiones, 2 microrutas/turno, 300 días:")
    print(f"  ahorro anual ≈ {pesos / 1e6:.1f} millones de COP")
    print()
    print("Esta cifra es una cota optimista. El modelo cubre la energía de")
    print("tracción, no toda la factura de combustible, y el ahorro se aplicó")
    print("sobre ese consumo parcial. Sobre la factura real el porcentaje es")
    print("menor. El número sirve para dimensionar el orden de magnitud y")
    print("para concluir que una flota pequeña no justifica el desarrollo.")
    print("=" * 72)


def main() -> int:
    salida = correr()
    imprimir_conclusiones(salida)

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    destino = DIR_RESULTADOS / "experimento.json"
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)

    print(f"\nResultados completos en {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
