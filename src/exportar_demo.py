"""
Exporta los datos del experimento al formato que consume el demo web.
=====================================================================

El demo vive en `docs/` y GitHub Pages lo publica como sitio estático. No hay
servidor ni base de datos: la página lee un único archivo generado por este
script.

Se emite como `datos.js` —un `window.DATOS = {...}`— y no como `.json`. El
motivo es práctico: `fetch` de un archivo local está bloqueado por la política
de mismo origen, así que un `.json` obligaría a levantar un servidor para ver
la página. Como `<script src>` no tiene esa restricción, el demo abre con doble
clic y también funciona publicado.

El archivo se arma pensando en el tamaño. Cada parada se guarda **una sola
vez** por microruta, con sus coordenadas y su altitud, y los dos órdenes de
visita se guardan como listas de índices sobre ese arreglo. Guardar las
coordenadas dos veces, una por cada orden, duplicaría el peso sin aportar
nada.

Ejecución:  python src/exportar_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from datos import DONA_JUANA, cargar_contenedores

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "resultados" / "experimento.json"
SALIDA = RAIZ / "docs" / "datos.js"


def main() -> int:
    if not ENTRADA.exists():
        print(f"Falta {ENTRADA}. Corra primero:  python src/experimento.py")
        return 1

    with open(ENTRADA, encoding="utf-8") as f:
        experimento = json.load(f)

    # Índice de contenedores por código, para resolver los órdenes guardados.
    contenedores = {}
    for localidad in experimento["configuracion"]["localidades"]:
        for p in cargar_contenedores(localidad):
            contenedores[p.id] = p

    microrutas = []
    for fila in experimento["microrutas"]:
        codigos = fila["orden_distancia"]
        posicion = {c: i for i, c in enumerate(codigos)}

        paradas = []
        for c in codigos:
            p = contenedores[c]
            paradas.append({
                "id": p.id,
                "lat": round(p.lat, 6),
                "lon": round(p.lon, 6),
                "alt": round(p.alt_m, 1),
                "cap": int(p.capacidad_l),
                "dir": p.direccion,
            })

        microrutas.append({
            "nombre": fila["microruta"],
            "localidad": fila["localidad"],
            "paradas": paradas,
            # Índices sobre `paradas`, no coordenadas repetidas.
            "ordenDistancia": list(range(len(codigos))),
            "ordenCombustible": [posicion[c] for c in fila["orden_combustible"]],
            "km": fila["km_ruta_distancia"],
            "kmCombustible": fila["km_ruta_combustible"],
            "litrosDistancia": fila["litros_ruta_distancia"],
            "litrosCombustible": fila["litros_ruta_combustible"],
            "ahorroPct": fila["ahorro_pct_total"],
            "ahorroLitros": fila["ahorro_litros"],
            "rangoAltitud": fila["rango_altitud_m"],
            "cargaKg": fila["carga_kg"],
            "desglose": fila["desglose_litros"],
        })

    # De mayor a menor ahorro: quien abra el demo ve primero un caso donde el
    # efecto se nota, no uno donde el ahorro es de dos milésimas.
    microrutas.sort(key=lambda m: -m["ahorroPct"])

    salida = {
        "relleno": {
            "lat": DONA_JUANA.lat,
            "lon": DONA_JUANA.lon,
            "alt": DONA_JUANA.alt_m,
            "nombre": "Relleno Sanitario Doña Juana",
        },
        "resumen": {
            "microrutas": experimento["configuracion"]["microrutas"],
            "contenedores": experimento["configuracion"]["contenedores_analizados"],
            "localidades": len(experimento["configuracion"]["localidades"]),
            "ahorroMedio": experimento["resultado"]["ahorro_pct_total"]["media"],
            "ic95": experimento["resultado"]["ahorro_pct_total"]["ic95"],
            "positivos": experimento["resultado"]["prueba_de_signos"]["positivos"],
            "total": (experimento["resultado"]["prueba_de_signos"]["positivos"]
                      + experimento["resultado"]["prueba_de_signos"]["negativos"]),
            "tercioAlto": experimento["tamizaje_por_desnivel"][
                "tercio_mayor_desnivel"]["ahorro_medio_pct"],
            "tercioBajo": experimento["tamizaje_por_desnivel"][
                "tercio_menor_desnivel"]["ahorro_medio_pct"],
            "corteDesnivel": experimento["tamizaje_por_desnivel"][
                "tercio_mayor_desnivel"]["desnivel_minimo_m"],
        },
        "microrutas": microrutas,
    }

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with open(SALIDA, "w", encoding="utf-8") as f:
        f.write("window.DATOS = ")
        json.dump(salida, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")

    peso = SALIDA.stat().st_size / 1024
    print(f"{SALIDA}  ({peso:.0f} KB, {len(microrutas)} microrutas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
