"""
Construcción de microrutas a partir del inventario de contenedores.
===================================================================

Un camión recolector no visita los 638 contenedores de una localidad en un
turno: llena su caja y va a descargar. Lo que se optimiza en la práctica es
una **microruta**: el conjunto de contenedores que un camión atiende entre
dos descargas.

Este módulo agrupa los contenedores en microrutas por cercanía, respetando
la capacidad del vehículo. Es una aproximación, y hay que decirlo con
claridad: **no son las microrutas reales del operador**. El esquema de rutas
de los concesionarios no es información pública al nivel de detalle de
secuencia de contenedores. Lo que se construye aquí es un conjunto de
agrupaciones geográficamente plausibles, que es lo que permite medir un
efecto promedio sin tener acceso al dato operativo.

Esa limitación acota lo que el experimento puede concluir. Mide cuánto
cambiaría el consumo al reordenar agrupaciones razonables de contenedores
cercanos. No mide cuánto ahorraría el operador en sus rutas actuales, que
podrían estar mejor o peor ordenadas que el punto de partida de aquí.
"""

from __future__ import annotations

from dataclasses import dataclass

from modelo import Camion, Punto, Residuo, distancia_km


@dataclass(frozen=True)
class Microruta:
    """Un grupo de contenedores que un camión atiende entre dos descargas."""

    localidad: str
    indice: int
    paradas: tuple[Punto, ...]

    @property
    def nombre(self) -> str:
        return f"{self.localidad} #{self.indice:02d}"

    @property
    def carga_kg(self) -> float:
        return sum(Residuo().masa_de(p.capacidad_l) for p in self.paradas)

    @property
    def alt_min(self) -> float:
        return min(p.alt_m for p in self.paradas)

    @property
    def alt_max(self) -> float:
        return max(p.alt_m for p in self.paradas)

    @property
    def rango_altitud_m(self) -> float:
        """Desnivel entre el contenedor más bajo y el más alto del grupo."""
        return self.alt_max - self.alt_min

    def __len__(self) -> int:
        return len(self.paradas)


def agrupar_por_capacidad(contenedores: list[Punto],
                          camion: Camion | None = None,
                          residuo: Residuo | None = None,
                          min_paradas: int = 6,
                          max_paradas: int | None = 20) -> list[list[Punto]]:
    """Agrupa contenedores cercanos en lotes que caben en un camión.

    El procedimiento es voraz y determinista: parte del contenedor más al
    sur aún sin asignar, y le va añadiendo el más cercano al centro del
    grupo hasta cerrarlo por capacidad o por número de paradas. Luego
    empieza un grupo nuevo con los que quedan.

    Partir siempre del extremo sur, y no de uno al azar, hace que dos
    corridas del experimento produzcan exactamente las mismas microrutas.

    Args:
        contenedores: Contenedores a repartir.
        camion: Determina la capacidad disponible.
        residuo: Determina cuánto pesa el contenido de cada contenedor.
        min_paradas: Los grupos con menos paradas que esto se descartan.
            Son los residuos del agrupamiento voraz —contenedores sueltos
            que quedaron sin vecinos— y no representan una microruta real.
        max_paradas: Tope de paradas por grupo. No es una restricción física
            sino de costo computacional: cada microruta se optimiza dos
            veces con un algoritmo genético y el tiempo crece rápido con el
            número de paradas. El tope se aplica *durante* el agrupamiento,
            no recortando grupos ya formados, para que ningún contenedor
            quede fuera del análisis. Con None manda solo la capacidad.

    Returns:
        Lista de grupos, cada uno una lista de contenedores.
    """
    camion = camion or Camion()
    residuo = residuo or Residuo()

    pendientes = sorted(contenedores, key=lambda p: (p.lat, p.lon, p.id))
    grupos: list[list[Punto]] = []

    while pendientes:
        semilla = pendientes.pop(0)
        grupo = [semilla]
        carga = residuo.masa_de(semilla.capacidad_l)

        while pendientes:
            if max_paradas is not None and len(grupo) >= max_paradas:
                break

            centro_lat = sum(p.lat for p in grupo) / len(grupo)
            centro_lon = sum(p.lon for p in grupo) / len(grupo)
            centro = Punto(lat=centro_lat, lon=centro_lon, alt_m=0.0)

            candidato = min(pendientes, key=lambda p: distancia_km(centro, p))
            peso = residuo.masa_de(candidato.capacidad_l)
            if carga + peso > camion.capacidad_kg:
                break

            pendientes.remove(candidato)
            grupo.append(candidato)
            carga += peso

        grupos.append(grupo)

    return [g for g in grupos if len(g) >= min_paradas]


def construir_microrutas(contenedores_por_localidad: dict[str, list[Punto]],
                         camion: Camion | None = None,
                         residuo: Residuo | None = None,
                         max_paradas: int | None = 20) -> list[Microruta]:
    """Arma las microrutas de todas las localidades analizadas.

    Args:
        contenedores_por_localidad: Contenedores con altitud, por localidad.
        camion: Parámetros del vehículo.
        residuo: Supuestos sobre el residuo.
        max_paradas: Tope de paradas por microruta, aplicado durante el
            agrupamiento. Ver `agrupar_por_capacidad`.

    Returns:
        Microrutas ordenadas por localidad e índice.
    """
    microrutas: list[Microruta] = []

    for localidad in sorted(contenedores_por_localidad):
        grupos = agrupar_por_capacidad(
            contenedores_por_localidad[localidad], camion, residuo,
            max_paradas=max_paradas)

        for i, grupo in enumerate(grupos, start=1):
            microrutas.append(Microruta(
                localidad=localidad,
                indice=i,
                paradas=tuple(grupo),
            ))

    return microrutas
