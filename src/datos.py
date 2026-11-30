"""
Carga de los datos públicos de contenerización y de altitud.
============================================================

Dos fuentes, ambas abiertas:

1. **Contenerización de Bogotá** — Infraestructura de Datos Espaciales
   para el Distrito Capital (IDECA), publicado por la UAESP.
   11.167 contenedores con dirección, capacidad en litros y tipo.
   Licencia CC BY-SA 4.0. Las coordenadas vienen en EPSG:3857
   (Web Mercator), no en latitud y longitud.

2. **Altitud** — modelo digital de elevación SRTM, consultado por
   coordenada y guardado en caché local. Resolución aproximada de
   30 m, error vertical reportado por debajo de 16 m.

El archivo de altitudes es una caché parcial: cubre las localidades
analizadas en el experimento, no los 11.167 contenedores. Un contenedor
sin altitud conocida se descarta explícitamente en lugar de rellenarse
con un valor inventado.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from modelo import Punto

# ---------------------------------------------------------------------------
# RUTAS DE LOS ARCHIVOS
# ---------------------------------------------------------------------------

DIR_DATOS = Path(__file__).resolve().parent.parent / "datos"
ARCHIVO_CONTENEDORES = DIR_DATOS / "contenerizacion.geojson"
ARCHIVO_ALTITUDES = DIR_DATOS / "elevaciones_todas.json"


# ---------------------------------------------------------------------------
# EL RELLENO SANITARIO
# ---------------------------------------------------------------------------

# Relleno Sanitario Doña Juana, único sitio de disposición final de Bogotá.
# Coordenadas y altitud del portón de ingreso de vehículos recolectores.
DONA_JUANA = Punto(
    lat=4.4917,
    lon=-74.1472,
    alt_m=2840.0,
    id="RSDJ",
    direccion="Relleno Sanitario Doña Juana, Usme",
)


# ---------------------------------------------------------------------------
# REPROYECCIÓN EPSG:3857 -> EPSG:4326
# ---------------------------------------------------------------------------

_RADIO_MERCATOR = 20_037_508.342_789_244   # semicircunferencia en metros


def mercator_a_geograficas(x: float, y: float) -> tuple[float, float]:
    """Convierte coordenadas Web Mercator a latitud y longitud.

    IDECA publica la capa en EPSG:3857, cuyas unidades son metros sobre
    una proyección cilíndrica. Para calcular distancias Haversine y para
    dibujar en un mapa hacen falta grados (EPSG:4326).

        lon = x / R · 180
        lat = grados( 2·atan(e^(y/R·π)) − π/2 )

    donde R es la mitad de la circunferencia terrestre en la proyección.

    Args:
        x: Coordenada este en metros.
        y: Coordenada norte en metros.

    Returns:
        Par (latitud, longitud) en grados decimales.
    """
    lon = x / _RADIO_MERCATOR * 180.0
    lat_rad = 2.0 * math.atan(math.exp(y / _RADIO_MERCATOR * math.pi)) - math.pi / 2.0
    return math.degrees(lat_rad), lon


# ---------------------------------------------------------------------------
# LOCALIDADES
# ---------------------------------------------------------------------------

# El campo IDLOCALID_ del GeoJSON trae el código de localidad como texto.
LOCALIDADES = {
    "1": "Usaquén",
    "2": "Chapinero",
    "3": "Santa Fe",
    "4": "San Cristóbal",
    "5": "Usme",
    "6": "Tunjuelito",
    "7": "Bosa",
    "8": "Kennedy",
    "9": "Fontibón",
    "10": "Engativá",
    "11": "Suba",
    "12": "Barrios Unidos",
    "13": "Teusaquillo",
    "14": "Los Mártires",
    "15": "Antonio Nariño",
    "16": "Puente Aranda",
    "17": "La Candelaria",
    "18": "Rafael Uribe Uribe",
    "19": "Ciudad Bolívar",
    "20": "Sumapaz",
}


def codigo_de(nombre: str) -> str:
    """Devuelve el código de localidad a partir de su nombre.

    La comparación ignora tildes y mayúsculas, para que "ciudad bolivar"
    encuentre a Ciudad Bolívar.
    """
    def normalizar(s: str) -> str:
        tabla = str.maketrans("áéíóúÁÉÍÓÚ", "aeiouAEIOU")
        return s.translate(tabla).strip().lower()

    objetivo = normalizar(nombre)
    for codigo, nom in LOCALIDADES.items():
        if normalizar(nom) == objetivo:
            return codigo
    raise ValueError(f"Localidad desconocida: {nombre!r}")


# ---------------------------------------------------------------------------
# CARGA
# ---------------------------------------------------------------------------

def _clave_altitud(lat: float, lon: float) -> str:
    """Clave con la que una coordenada se guarda en la caché de altitudes.

    La caché se generó redondeando a seis decimales y convirtiendo a texto
    con `str`, que suprime los ceros finales: 4.495142 pero -74.10739.
    Reproducir ese mismo formato es lo que permite reencontrar la altitud.
    Seis decimales equivalen a unos 11 cm, muy por debajo del error del
    modelo de elevación, así que el redondeo no pierde información útil.
    """
    return f"{round(lat, 6)},{round(lon, 6)}"


def cargar_altitudes(archivo: Path | None = None) -> dict[str, float]:
    """Lee la caché de altitudes consultadas al modelo SRTM."""
    archivo = archivo or ARCHIVO_ALTITUDES
    with open(archivo, encoding="utf-8") as f:
        return json.load(f)


def cargar_contenedores(localidad: str | None = None,
                        solo_con_altitud: bool = True,
                        incluir_aprovechables: bool = False,
                        archivo: Path | None = None) -> list[Punto]:
    """Carga los contenedores del registro de IDECA como puntos con altitud.

    Args:
        localidad: Nombre de la localidad a filtrar, por ejemplo
            "Ciudad Bolívar". Si es None, devuelve toda la ciudad.
        solo_con_altitud: Si es True, descarta los contenedores cuya altitud
            no está en la caché. Es el comportamiento correcto para el
            experimento: sin altitud no se puede evaluar el modelo.
        incluir_aprovechables: Los contenedores de material aprovechable
            (APROVECHAB == 'S') los recoge un operador distinto, con otra
            flota y otro destino, así que por defecto se excluyen.
        archivo: Ruta alternativa al GeoJSON.

    Returns:
        Lista de puntos ordenada por identificador, para que dos corridas
        del mismo filtro produzcan exactamente la misma lista.
    """
    archivo = archivo or ARCHIVO_CONTENEDORES
    with open(archivo, encoding="utf-8") as f:
        capa = json.load(f)

    altitudes = cargar_altitudes()
    codigo = codigo_de(localidad) if localidad else None

    puntos: list[Punto] = []
    for rasgo in capa["features"]:
        props = rasgo["properties"]

        if codigo is not None and str(props.get("IDLOCALID_")) != codigo:
            continue

        aprovechable = props.get("APROVECHAB") == "S"
        if aprovechable and not incluir_aprovechables:
            continue

        x, y = rasgo["geometry"]["coordinates"]
        lat, lon = mercator_a_geograficas(x, y)

        alt = altitudes.get(_clave_altitud(lat, lon))
        if alt is None:
            if solo_con_altitud:
                continue
            alt = float("nan")

        puntos.append(Punto(
            lat=lat,
            lon=lon,
            alt_m=float(alt),
            id=str(props.get("CODINTERNO") or ""),
            capacidad_l=float(props.get("CAPACIDAD") or 0.0),
            aprovechable=aprovechable,
            direccion=str(props.get("DIRECCION") or ""),
        ))

    puntos.sort(key=lambda p: (p.id, p.lat, p.lon))
    return puntos


def resumen_cobertura(archivo: Path | None = None) -> dict[str, dict[str, int]]:
    """Cuenta, por localidad, cuántos contenedores tienen altitud conocida.

    Sirve para documentar con honestidad el alcance del experimento: qué
    parte de la ciudad se analizó y qué parte quedó fuera por falta de
    datos de elevación.
    """
    archivo = archivo or ARCHIVO_CONTENEDORES
    with open(archivo, encoding="utf-8") as f:
        capa = json.load(f)

    altitudes = cargar_altitudes()
    conteo: dict[str, dict[str, int]] = {}

    for rasgo in capa["features"]:
        props = rasgo["properties"]
        nombre = LOCALIDADES.get(str(props.get("IDLOCALID_")), "sin localidad")
        fila = conteo.setdefault(nombre, {"total": 0, "con_altitud": 0})
        fila["total"] += 1

        x, y = rasgo["geometry"]["coordinates"]
        lat, lon = mercator_a_geograficas(x, y)
        if _clave_altitud(lat, lon) in altitudes:
            fila["con_altitud"] += 1

    return dict(sorted(conteo.items(), key=lambda kv: -kv[1]["con_altitud"]))
