"""
Figuras del experimento.
========================

Cuatro figuras, cada una con un trabajo distinto:

  1. La distribución del ahorro en las 36 microrutas, con su intervalo de
     confianza. Es el resultado principal.
  2. El desglose del consumo por término físico, que muestra qué parte del
     consumo puede cambiar un reordenamiento y qué parte no.
  3. El ahorro contra el desnivel, que muestra un resultado negativo: no hay
     predictor utilizable.
  4. La topografía de los contenedores analizados frente al relleno, que es
     el contexto geográfico del problema.

Ejecución:  python src/figuras.py   (requiere haber corrido experimento.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

from datos import DONA_JUANA, cargar_contenedores
from estadistica import pearson

DIR_RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"

# Paleta validada para visión con deficiencia de color: los tres primeros
# slots de una paleta categórica verificada con un validador de separación
# perceptual (ΔE CVD ≥ 8 en todos los pares). No son colores elegidos a ojo.
AZUL = "#2a78d6"
NARANJA = "#eb6834"
AQUA = "#1baf7a"
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_SUAVE = "#52514e"
GRIS_TENUE = "#d8d7d2"

# Rampa secuencial de un solo tono, claro a oscuro, para magnitud continua.
RAMPA_AZUL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
              "#184f95", "#0d366b"]


def es(valor: float, decimales: int | None = None) -> str:
    """Formatea un número con la convención española: coma decimal, punto de miles.

    Matplotlib escribe «1116» y «2.23» porque usa la convención inglesa. El
    README y el demo web escriben «1.116» y «2,23». Que las figuras usen otra
    convención se nota de inmediato en una lectura atenta, y estas figuras son
    lo primero que ve quien llega al proyecto.

    No se usa el módulo `locale` porque exige que el sistema tenga instalada
    la configuración regional española, lo que no se puede dar por sentado en
    la máquina de otra persona ni en un servidor de integración continua.
    """
    if decimales is None:
        decimales = 0 if float(valor).is_integer() else 2

    texto = f"{valor:,.{decimales}f}"
    # Se intercambian los separadores usando un carácter puente para no
    # pisar el resultado a medio camino.
    return texto.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _formateador_es(valor, _posicion=None) -> str:
    """Versión de `es` para las marcas de los ejes de matplotlib."""
    return es(valor)


def _preparar(ax) -> None:
    """Deja los ejes recesivos: la tinta es para los datos, no para el marco."""
    ax.set_facecolor(SUPERFICIE)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(GRIS_TENUE)
        ax.spines[lado].set_linewidth(0.8)
    ax.tick_params(colors=TINTA_SUAVE, labelsize=9, length=3, width=0.8)
    ax.grid(axis="y", color=GRIS_TENUE, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)

    formato = matplotlib.ticker.FuncFormatter(_formateador_es)
    ax.xaxis.set_major_formatter(formato)
    ax.yaxis.set_major_formatter(formato)


def _titular(ax, titulo: str, subtitulo: str) -> None:
    """Pone título y subtítulo alineados a la izquierda, sin que se pisen.

    El subtítulo se coloca justo encima del área de datos y el título por
    encima de él, con separación suficiente para que no colisionen cuando
    las etiquetas del eje desplazan los ejes.
    """
    ax.set_title(titulo, color=TINTA, fontsize=12.5, fontweight="bold",
                 pad=30, loc="left")
    ax.text(0, 1.018, subtitulo, transform=ax.transAxes,
            color=TINTA_SUAVE, fontsize=9.5, va="bottom")


def _guardar(fig, nombre: str) -> Path:
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    destino = DIR_FIGURAS / nombre
    fig.savefig(destino, dpi=200, bbox_inches="tight", facecolor=SUPERFICIE)
    plt.close(fig)
    print(f"  {destino}")
    return destino


# ---------------------------------------------------------------------------
# 1. DISTRIBUCIÓN DEL AHORRO
# ---------------------------------------------------------------------------

def figura_distribucion(datos: dict) -> None:
    """Cada microruta, un punto. La banda es el intervalo de confianza.

    Se grafican las 36 observaciones y no solo el promedio, porque el
    promedio esconde lo que más importa aquí: que el efecto es pequeño en
    la mayoría de los casos y grande en unos pocos.
    """
    filas = sorted(datos["microrutas"], key=lambda f: f["ahorro_pct_total"])
    ahorros = [f["ahorro_pct_total"] for f in filas]
    res = datos["resultado"]["ahorro_pct_total"]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    _preparar(ax)

    ax.axhspan(res["ic95"][0], res["ic95"][1], color=AZUL, alpha=0.12, zorder=1)
    ax.axhline(res["media"], color=AZUL, linewidth=2, zorder=3)
    ax.axhline(0, color=TINTA_SUAVE, linewidth=1, linestyle=(0, (4, 3)), zorder=2)

    x = range(len(ahorros))
    colores = [NARANJA if a <= 0 else AZUL for a in ahorros]
    ax.scatter(x, ahorros, s=46, c=colores, edgecolors=SUPERFICIE,
               linewidths=1.4, zorder=4)

    ax.text(0.5, res["media"], f" media {es(res['media'], 2)} %",
            transform=ax.get_yaxis_transform(), color=AZUL, fontsize=10,
            fontweight="bold", va="bottom", ha="left")
    ax.text(0.5, res["ic95"][1], f" IC 95 %  {es(res['ic95'][0], 2)} – {es(res['ic95'][1], 2)} %",
            transform=ax.get_yaxis_transform(), color=TINTA_SUAVE, fontsize=9,
            va="bottom", ha="left")

    # La etiqueta del peor caso va por debajo del eje cero, donde no hay
    # puntos, con una guía fina hasta su observación.
    peor = filas[0]
    ax.annotate(f"{peor['microruta']}: {es(peor['ahorro_pct_total'], 2)} %",
                xy=(0, ahorros[0]), xytext=(18, -34),
                textcoords="offset points", color=NARANJA, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=NARANJA, linewidth=0.9,
                                shrinkA=0, shrinkB=4))

    _titular(ax,
             "Ahorro de combustible al optimizar por consumo en vez de por distancia",
             f"{len(ahorros)} microrutas, "
             f"{es(datos['configuracion']['contenedores_analizados'])} contenedores "
             f"reales, 6 localidades de Bogotá")
    ax.set_xlabel("microrutas, ordenadas por ahorro", color=TINTA_SUAVE, fontsize=10)
    ax.set_ylabel("ahorro de combustible (%)", color=TINTA_SUAVE, fontsize=10)
    ax.set_xticks([])

    s = datos["resultado"]["prueba_de_signos"]
    ax.text(0.5, -0.13,
            f"{s['positivos']} de {s['positivos'] + s['negativos']} microrutas mejoran "
            f"(prueba de signos, p = {es(s['p_valor'] * 1e8, 1)}e-08)",
            transform=ax.transAxes, ha="center", color=TINTA_SUAVE, fontsize=9.5)

    ax.legend(handles=[
        Line2D([], [], marker="o", color="none", markerfacecolor=AZUL,
               markeredgecolor=SUPERFICIE, markersize=8, label="mejora"),
        Line2D([], [], marker="o", color="none", markerfacecolor=NARANJA,
               markeredgecolor=SUPERFICIE, markersize=8, label="empeora"),
    ], frameon=False, loc="upper left", fontsize=9, labelcolor=TINTA_SUAVE)

    _guardar(fig, "01-ahorro-por-microruta.png")


# ---------------------------------------------------------------------------
# 2. DESGLOSE DEL CONSUMO
# ---------------------------------------------------------------------------

def figura_desglose(datos: dict) -> None:
    """Qué parte del consumo depende del orden y qué parte es irreducible.

    Esta figura es la que acota el resultado. Si el 31 % del consumo no
    puede cambiar por reordenar, el techo del método está ahí, y conviene
    mostrarlo junto al ahorro en lugar de dejarlo en una nota al pie.
    """
    filas = datos["microrutas"]
    n = len(filas)
    terminos = ["gravedad", "rodadura", "inercia", "aerodinamica", "ralenti"]
    etiquetas = {
        "gravedad": "Gravedad\nsubir la carga",
        "rodadura": "Rodadura\nmasa × distancia",
        "inercia": "Inercia\narrancar en cada parada",
        "aerodinamica": "Aerodinámica\nno depende de la masa",
        "ralenti": "Ralentí\nservicio de contenedores",
    }
    depende_del_orden = {"gravedad", "rodadura", "inercia"}

    medias = {t: sum(f["desglose_litros"][t] for f in filas) / n for t in terminos}
    total = sum(medias.values())

    fig, ax = plt.subplots(figsize=(9, 4.6))
    _preparar(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRIS_TENUE, linewidth=0.6, alpha=0.7)

    y = list(range(len(terminos)))[::-1]
    for yi, t in zip(y, terminos):
        color = AZUL if t in depende_del_orden else GRIS_TENUE
        ax.barh(yi, medias[t], height=0.62, color=color,
                edgecolor=SUPERFICIE, linewidth=2)
        pct = 100 * medias[t] / total
        ax.text(medias[t] + total * 0.012, yi,
                f"{es(medias[t], 2)} L   ({es(pct, 0)} %)",
                va="center", color=TINTA, fontsize=9.5)

    ax.set_yticks(y)
    ax.set_yticklabels([etiquetas[t] for t in terminos], fontsize=9.5,
                       color=TINTA)
    ax.set_xlim(0, total * 0.62)

    optimizable = 100 * sum(medias[t] for t in depende_del_orden) / total
    _titular(ax, "De qué está hecho el consumo de una microruta",
             f"promedio de {n} microrutas, {es(total, 2)} L modelados por microruta, "
             f"solo el {es(optimizable, 0)} % puede cambiar al reordenar")
    ax.set_xlabel("litros de diésel (energía de tracción y ralentí de servicio)",
                  color=TINTA_SUAVE, fontsize=10)

    ax.legend(handles=[
        Line2D([], [], marker="s", color="none", markerfacecolor=AZUL,
               markersize=9, label="depende del orden de recolección"),
        Line2D([], [], marker="s", color="none", markerfacecolor=GRIS_TENUE,
               markersize=9, label="irreducible por reordenamiento"),
    ], frameon=False, loc="lower right", fontsize=9, labelcolor=TINTA_SUAVE)

    _guardar(fig, "02-desglose-del-consumo.png")


# ---------------------------------------------------------------------------
# 3. EL PREDICTOR
# ---------------------------------------------------------------------------

def figura_predictor(datos: dict) -> None:
    """Dónde conviene aplicar el método, y por qué Pearson no lo veía.

    El eje x está en escala logarítmica porque los desniveles abarcan dos
    órdenes de magnitud, de 2 a 392 m. En escala lineal, la mitad de las
    observaciones se apelotonan contra el eje y una sola domina el ancho de
    la figura, que es justamente lo que hacía que una recta de mínimos
    cuadrados describiera mal estos datos.
    """
    filas = datos["microrutas"]
    x = [f["rango_altitud_m"] for f in filas]
    y = [f["ahorro_pct_total"] for f in filas]

    corr = datos["correlaciones_con_el_ahorro"]["rango_altitud_m"]
    mc = datos["control_de_comparaciones_multiples"]
    t = datos["tamizaje_por_desnivel"]
    alto, bajo = t["tercio_mayor_desnivel"], t["tercio_menor_desnivel"]

    fig, ax = plt.subplots(figsize=(9, 5.4))
    _preparar(ax)
    ax.set_xscale("log")
    # En escala logarítmica matplotlib rotula con potencias de diez, que acá
    # no significan nada: lo legible son los metros de desnivel.
    ax.set_xticks([2, 5, 10, 25, 50, 100, 200, 400])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_formateador_es))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    ax.scatter(x, y, s=54, c=AZUL, alpha=0.8, edgecolors=SUPERFICIE,
               linewidths=1.4, zorder=4)

    # Las medias de los tercios extremos: la regla operativa, dibujada.
    ax.hlines(bajo["ahorro_medio_pct"], min(x), bajo["desnivel_maximo_m"],
              color=NARANJA, linewidth=2.5, zorder=5)
    ax.hlines(alto["ahorro_medio_pct"], alto["desnivel_minimo_m"], max(x),
              color=NARANJA, linewidth=2.5, zorder=5)

    ax.annotate(f"menor desnivel: {es(bajo['ahorro_medio_pct'], 2)} %",
                xy=(min(x), bajo["ahorro_medio_pct"]),
                xytext=(0, 10), textcoords="offset points", ha="left",
                color=NARANJA, fontsize=9.5, fontweight="bold")
    ax.annotate(f"mayor desnivel: {es(alto['ahorro_medio_pct'], 2)} %",
                xy=(max(x), alto["ahorro_medio_pct"]),
                xytext=(0, 12), textcoords="offset points", ha="right",
                color=NARANJA, fontsize=9.5, fontweight="bold")

    # El punto de alto apalancamiento que hundía el coeficiente de Pearson.
    # La nota va a la zona vacía de abajo a la derecha.
    i = max(range(len(x)), key=lambda k: x[k])
    ax.annotate("aislada en el eje x: arrastra\n"
                "la recta de mínimos cuadrados\n"
                "y hunde el valor de Pearson",
                xy=(x[i], y[i]), xytext=(-8, 96), textcoords="offset points",
                ha="right", va="bottom", color=TINTA_SUAVE, fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=TINTA_SUAVE,
                                linewidth=0.9, shrinkA=0, shrinkB=6))

    _titular(ax, "El desnivel de la microruta sí predice dónde vale la pena",
             f"Spearman \u03c1 = {es(corr['spearman_r'], 3)}, p = {es(corr['spearman_p'] * 1e6, 1)}e-06, "
             f"único predictor de {mc['pruebas_realizadas']} que sobrevive "
             f"Bonferroni (p < {es(mc['umbral_bonferroni'], 4)})")
    ax.set_xlabel("desnivel entre el contenedor más bajo y el más alto, "
                  "escala logarítmica (m)", color=TINTA_SUAVE, fontsize=10)
    ax.set_ylabel("ahorro de combustible (%)", color=TINTA_SUAVE, fontsize=10)

    ax.text(0.015, 0.96,
            f"Pearson r = {es(corr['pearson_r'], 3)} (p = {es(corr['pearson_p'], 3)}) "
            f"no habría sobrevivido:\nmide relación lineal, y esta relación "
            f"es monótona pero no lineal.",
            transform=ax.transAxes, ha="left", va="top",
            color=TINTA_SUAVE, fontsize=9,
            bbox=dict(boxstyle="round,pad=0.5", facecolor=SUPERFICIE,
                      edgecolor=GRIS_TENUE, linewidth=0.8))

    _guardar(fig, "03-predictor-del-ahorro.png")


# ---------------------------------------------------------------------------
# 4. CONTEXTO GEOGRÁFICO
# ---------------------------------------------------------------------------

def figura_topografia(localidades: list[str]) -> None:
    """Dónde están los contenedores y a qué altura, frente al relleno.

    Explica de un vistazo por qué el término gravitatorio domina: todos los
    contenedores están por debajo de Doña Juana, así que el camión sube
    cargado en cada viaje de disposición. Era lo contrario de lo que
    supusimos al empezar.
    """
    puntos: list = []
    for loc in localidades:
        puntos.extend(cargar_contenedores(loc))

    alt = [p.alt_m for p in puntos]
    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    _preparar(ax)
    ax.grid(visible=False)

    mapa = matplotlib.colors.LinearSegmentedColormap.from_list(
        "altitud", RAMPA_AZUL)
    dispersion = ax.scatter([p.lon for p in puntos], [p.lat for p in puntos],
                            c=alt, cmap=mapa, s=13, alpha=0.9, linewidths=0)

    # Porcentaje calculado, no afirmado: hay cinco contenedores en los cerros
    # orientales por encima del relleno, y el texto debe reflejarlo.
    debajo = sum(1 for a in alt if a < DONA_JUANA.alt_m)
    pct_debajo = 100 * debajo / len(alt)

    ax.scatter([DONA_JUANA.lon], [DONA_JUANA.lat], s=190, marker="*",
               color=NARANJA, edgecolors=SUPERFICIE, linewidths=1.6, zorder=5)
    ax.annotate(f"Relleno Doña Juana, {es(DONA_JUANA.alt_m)} m\n"
                f"por encima del {es(pct_debajo, 1)} % de los contenedores",
                xy=(DONA_JUANA.lon, DONA_JUANA.lat), xytext=(14, -4),
                textcoords="offset points", color=TINTA, fontsize=9,
                fontweight="bold")

    barra = fig.colorbar(dispersion, ax=ax, shrink=0.72, pad=0.02)
    barra.set_label("altitud (m s. n. m.)", color=TINTA_SUAVE, fontsize=9.5)
    barra.ax.tick_params(colors=TINTA_SUAVE, labelsize=8.5)
    barra.outline.set_visible(False)

    _titular(ax, "El camión sube cargado en casi todos los viajes de disposición",
             f"{es(len(puntos))} contenedores del registro de la UAESP, "
             f"altitudes entre {es(min(alt))} y {es(max(alt))} m, "
             f"{len(alt) - debajo} por encima del relleno, todos en los cerros "
             f"orientales")
    ax.set_xlabel("longitud", color=TINTA_SUAVE, fontsize=10)
    ax.set_ylabel("latitud", color=TINTA_SUAVE, fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")

    _guardar(fig, "04-topografia.png")


# ---------------------------------------------------------------------------

def main() -> int:
    archivo = DIR_RESULTADOS / "experimento.json"
    if not archivo.exists():
        print(f"Falta {archivo}. Corra primero:  python src/experimento.py")
        return 1

    with open(archivo, encoding="utf-8") as f:
        datos = json.load(f)

    print("Generando figuras...")
    figura_distribucion(datos)
    figura_desglose(datos)
    figura_predictor(datos)
    figura_topografia(datos["configuracion"]["localidades"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
