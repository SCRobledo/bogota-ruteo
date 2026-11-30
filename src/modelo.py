"""
Modelo físico del consumo de combustible de un camión recolector.
=================================================================

El supuesto central de este trabajo es que la distancia recorrida no es un
buen indicador del costo de una ruta de recolección en una ciudad de montaña.
Lo que cuesta combustible es vencer cuatro resistencias:

    1. **Rodadura** — proporcional a la masa y a la distancia.
    2. **Gravedad** — proporcional a la masa y al desnivel ascendido.
    3. **Inercia** — cada arranque tras una parada acelera la masa cargada
       hasta la velocidad de marcha, y esa energía se pierde en el frenado
       siguiente.
    4. **Aerodinámica** — proporcional al cuadrado de la velocidad, y
       *no* a la masa.

Los tres primeros términos crecen con la masa, y la masa depende de cuántos
contenedores se han recogido ya. De ahí que el orden de recolección altere el
consumo aunque la distancia sea idéntica. El cuarto no depende del orden, y
el ralentí durante el servicio de cada contenedor tampoco.

Las bajadas no devuelven energía: un camión diésel disipa en los frenos la
energía potencial que pierde. Por eso solo se contabilizan los tramos
ascendentes.

ALCANCE DEL MODELO
------------------
Esto calcula la **energía de tracción** más el ralentí de servicio. No es el
consumo total de la factura de combustible. Quedan fuera las cargas auxiliares
(el sistema hidráulico de compactación), el arranque en frío, el comportamiento
del conductor y la pérdida de eficiencia del motor a carga parcial. Por eso el
modelo arroja cifras por debajo de los 40–60 L/100 km que reportan los
operadores reales, y la prueba `test_el_modelo_subestima_el_consumo_real` fija
esa diferencia de forma explícita en lugar de disimularla con parámetros
ajustados a conveniencia.

La consecuencia para los resultados es directa y hay que decirla: un ahorro
expresado como porcentaje del consumo modelado es un porcentaje **mayor** que
el mismo ahorro sobre la factura total. El experimento reporta las dos cifras.

Todos los parámetros son públicos y modificables. Los valores por defecto
corresponden a un vehículo recolector de carga trasera de dos ejes, el más
común en la operación de Bogotá.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# CONSTANTES FÍSICAS
# ---------------------------------------------------------------------------

GRAVEDAD = 9.81                 # m/s²
RADIO_TIERRA_KM = 6371.0        # radio medio terrestre

# Densidad del aire a 2.600 m sobre el nivel del mar y 14 °C, la altitud y la
# temperatura típicas de Bogotá. Al nivel del mar sería 1,225 kg/m³: el aire
# de la sabana es un 25 % menos denso, lo que reduce la resistencia
# aerodinámica. Es un detalle menor en el total, pero es gratis acertarlo.
DENSIDAD_AIRE_BOGOTA = 0.90     # kg/m³


# ---------------------------------------------------------------------------
# PARÁMETROS DEL VEHÍCULO Y DEL RESIDUO
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Camion:
    """Parámetros de un vehículo recolector.

    Attributes:
        tara_kg: Masa del vehículo vacío.
        capacidad_kg: Carga útil máxima antes de tener que descargar.
        coef_rodadura: Coeficiente de resistencia a la rodadura. El rango
            habitual en asfalto urbano para neumáticos de camión es 0,006
            a 0,010.
        poder_calorifico_MJ_L: Energía contenida en un litro de diésel.
        eficiencia: Fracción de esa energía que llega a las ruedas. En ciclo
            urbano con paradas frecuentes, un motor diésel pesado se mueve
            entre 0,30 y 0,40.
        factor_vial: Multiplicador sobre la distancia en línea recta para
            aproximar el recorrido real por la malla de calles.
        area_frontal_m2: Producto del coeficiente de arrastre por el área
            frontal (CdA). Un recolector de caja alta ronda los 6 m².
        velocidad_kmh: Velocidad de marcha entre contenedores. En recolección
            urbana nocturna es baja y bastante constante.
        consumo_ralenti_L_h: Consumo del motor detenido con el hidráulico
            operando. Es la factura del tiempo de servicio de cada contenedor.
        servicio_min: Minutos que toma vaciar un contenedor: posicionar el
            camión, engancharlo, volcarlo y compactar.
    """

    tara_kg: float = 10_000.0
    capacidad_kg: float = 10_000.0
    coef_rodadura: float = 0.008
    poder_calorifico_MJ_L: float = 35.8
    eficiencia: float = 0.35
    factor_vial: float = 1.35
    area_frontal_m2: float = 6.0
    velocidad_kmh: float = 30.0
    consumo_ralenti_L_h: float = 3.0
    servicio_min: float = 2.0

    @property
    def energia_util_MJ_por_litro(self) -> float:
        """Energía mecánica aprovechable por litro de combustible."""
        return self.poder_calorifico_MJ_L * self.eficiencia

    @property
    def velocidad_ms(self) -> float:
        """Velocidad de marcha en metros por segundo."""
        return self.velocidad_kmh / 3.6

    @property
    def litros_por_contenedor_ralenti(self) -> float:
        """Combustible quemado en ralentí al atender un contenedor.

        No depende del orden de visita: atender veinte contenedores cuesta
        lo mismo en cualquier secuencia. Entra en el total porque es parte
        real del consumo, pero es un sumando constante para el optimizador.
        """
        return self.consumo_ralenti_L_h * self.servicio_min / 60.0


@dataclass(frozen=True)
class Residuo:
    """Supuestos sobre el residuo contenido en los contenedores.

    Attributes:
        densidad_kg_m3: Densidad del residuo sin compactar dentro del
            contenedor. La literatura para residuo doméstico urbano reporta
            entre 150 y 250 kg/m³.
        llenado: Fracción de llenado media en el momento de la recolección.
            Es el supuesto más débil del modelo mientras no haya telemetría
            real de los contenedores.
    """

    densidad_kg_m3: float = 180.0
    llenado: float = 0.75

    def masa_de(self, capacidad_litros: float) -> float:
        """Masa estimada del residuo en un contenedor, en kilogramos."""
        return capacidad_litros / 1000.0 * self.densidad_kg_m3 * self.llenado


# ---------------------------------------------------------------------------
# PUNTOS GEOGRÁFICOS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Punto:
    """Una ubicación con altitud: un contenedor o el relleno sanitario.

    Attributes:
        lat: Latitud en grados decimales (EPSG:4326).
        lon: Longitud en grados decimales (EPSG:4326).
        alt_m: Altitud sobre el nivel del mar, en metros.
        id: Identificador del contenedor en el registro de la UAESP.
        capacidad_l: Capacidad del contenedor en litros. Cero para el depósito.
        aprovechable: True si el contenedor es de residuo reciclable.
        direccion: Dirección registrada, para trazabilidad.
    """

    lat: float
    lon: float
    alt_m: float
    id: str = ""
    capacidad_l: float = 0.0
    aprovechable: bool = False
    direccion: str = ""


def distancia_km(a: Punto, b: Punto, camion: Camion | None = None) -> float:
    """Distancia entre dos puntos por la fórmula de Haversine.

    Haversine da la distancia sobre la superficie terrestre a partir de
    coordenadas geográficas. Es la medida correcta aquí: una distancia
    euclidiana sobre grados acumularía error con la separación y con la
    latitud.

    Si se pasa un camión, el resultado se multiplica por su factor vial para
    aproximar el recorrido por calles en lugar de la línea recta.
    """
    lat1, lon1 = math.radians(a.lat), math.radians(a.lon)
    lat2, lon2 = math.radians(b.lat), math.radians(b.lon)

    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    d = RADIO_TIERRA_KM * 2 * math.atan2(math.sqrt(h), math.sqrt(1 - h))

    return d * camion.factor_vial if camion else d


# ---------------------------------------------------------------------------
# CONSUMO DE COMBUSTIBLE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConsumoTramo:
    """Consumo de un tramo, desglosado por término físico. Todo en litros."""

    rodadura: float
    gravedad: float
    inercia: float
    aerodinamica: float

    @property
    def total(self) -> float:
        return self.rodadura + self.gravedad + self.inercia + self.aerodinamica

    @property
    def dependiente_de_la_masa(self) -> float:
        """Parte del consumo que cambia según cuánta carga lleve el camión.

        Es la única parte que el orden de recolección puede alterar.
        """
        return self.rodadura + self.gravedad + self.inercia


def consumo_tramo(origen: Punto, destino: Punto, masa_kg: float,
                  camion: Camion, arranca_detenido: bool = True) -> ConsumoTramo:
    """Combustible consumido al recorrer un tramo con una masa dada.

    El trabajo mecánico se descompone en cuatro términos:

        W_rodadura     = Crr · m · g · d
        W_gravedad     = m · g · Δh                 (solo si Δh > 0)
        W_inercia      = ½ · m · v²                 (solo si arranca detenido)
        W_aerodinamica = ½ · ρ · CdA · v² · d

    La energía se divide entre la energía útil por litro para obtener el
    consumo. Las bajadas aportan cero al término gravitatorio: la energía
    potencial se disipa en los frenos y no reduce el consumo del tramo.

    El término de inercia merece una nota. Acelerar la masa del camión hasta
    la velocidad de marcha cuesta ½mv², y esa energía cinética se pierde
    íntegra en el frenado de la parada siguiente. Con veinte contenedores son
    veinte aceleraciones, y cada una cuesta más que la anterior porque el
    camión va más cargado. Depende de la masa, luego depende del orden: por
    eso está en el modelo y no en la lista de constantes.

    Args:
        origen: Punto de partida del tramo.
        destino: Punto de llegada.
        masa_kg: Masa total del vehículo durante el tramo, tara más carga.
        camion: Parámetros del vehículo.
        arranca_detenido: True si el tramo empieza desde una parada, lo que
            obliga a pagar la aceleración.

    Returns:
        ConsumoTramo con los cuatro términos en litros.
    """
    metros = distancia_km(origen, destino, camion) * 1000.0
    v = camion.velocidad_ms
    por_litro = camion.energia_util_MJ_por_litro

    w_rodadura = camion.coef_rodadura * masa_kg * GRAVEDAD * metros
    w_gravedad = masa_kg * GRAVEDAD * max(0.0, destino.alt_m - origen.alt_m)
    # Solo se paga la aceleración si el camión efectivamente se desplaza:
    # un tramo de longitud cero no implica arrancar.
    w_inercia = 0.5 * masa_kg * v ** 2 if (arranca_detenido and metros > 0) else 0.0
    w_aero = 0.5 * DENSIDAD_AIRE_BOGOTA * camion.area_frontal_m2 * v ** 2 * metros

    return ConsumoTramo(
        rodadura=w_rodadura / 1e6 / por_litro,
        gravedad=w_gravedad / 1e6 / por_litro,
        inercia=w_inercia / 1e6 / por_litro,
        aerodinamica=w_aero / 1e6 / por_litro,
    )


def litros_tramo(origen: Punto, destino: Punto, masa_kg: float,
                 camion: Camion, arranca_detenido: bool = True) -> float:
    """Litros consumidos en un tramo. Atajo sobre `consumo_tramo`."""
    return consumo_tramo(origen, destino, masa_kg, camion, arranca_detenido).total


# ---------------------------------------------------------------------------
# EVALUACIÓN DE UNA RUTA COMPLETA
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResultadoRuta:
    """Resumen del costo de recorrer una ruta en un orden determinado.

    Attributes:
        litros: Consumo total modelado, tracción más ralentí de servicio.
        distancia_km: Longitud del circuito, con factor vial aplicado.
        carga_final_kg: Residuo transportado al depósito.
        desnivel_ascendido_m: Suma de los ascensos del recorrido.
        litros_rodadura: Término de resistencia a la rodadura.
        litros_gravedad: Término gravitatorio.
        litros_inercia: Término de aceleración tras cada parada.
        litros_aerodinamica: Término aerodinámico.
        litros_ralenti: Ralentí durante el servicio de los contenedores.
    """

    litros: float
    distancia_km: float
    carga_final_kg: float
    desnivel_ascendido_m: float
    litros_rodadura: float
    litros_gravedad: float
    litros_inercia: float
    litros_aerodinamica: float
    litros_ralenti: float

    @property
    def litros_dependientes_del_orden(self) -> float:
        """Parte del consumo que el orden de recolección puede cambiar.

        Los términos proporcionales a la masa. Es el denominador correcto
        para preguntar "de lo que se puede mejorar, cuánto se mejoró"; el
        denominador correcto para la factura de combustible es `litros`.
        """
        return self.litros_rodadura + self.litros_gravedad + self.litros_inercia

    @property
    def fraccion_gravedad(self) -> float:
        """Qué parte del consumo total se debe a vencer la pendiente."""
        return self.litros_gravedad / self.litros if self.litros else 0.0

    @property
    def fraccion_optimizable(self) -> float:
        """Qué parte del consumo total es sensible al orden de visita."""
        return (self.litros_dependientes_del_orden / self.litros
                if self.litros else 0.0)


def evaluar_ruta(orden: list[Punto], deposito: Punto,
                 camion: Camion | None = None,
                 residuo: Residuo | None = None) -> ResultadoRuta:
    """Calcula el costo de recorrer las paradas en el orden dado.

    El recorrido parte del depósito con el camión vacío, visita cada parada
    acumulando la carga recogida y regresa al depósito con la carga completa.
    La carga de cada contenedor se suma *después* de llegar a él, porque el
    peso solo afecta a los tramos posteriores.

    Args:
        orden: Secuencia de paradas a visitar.
        deposito: Punto de salida y de descarga.
        camion: Parámetros del vehículo. Si se omite, se usan los de serie.
        residuo: Supuestos sobre el residuo. Si se omite, los de serie.

    Returns:
        ResultadoRuta con el consumo desglosado.
    """
    camion = camion or Camion()
    residuo = residuo or Residuo()

    masa = camion.tara_kg
    posicion = deposito
    distancia = desnivel = 0.0
    rod = gra = ine = aer = 0.0

    def acumular(desde: Punto, hasta: Punto, m: float) -> None:
        nonlocal distancia, desnivel, rod, gra, ine, aer
        c = consumo_tramo(desde, hasta, m, camion, arranca_detenido=True)
        rod += c.rodadura
        gra += c.gravedad
        ine += c.inercia
        aer += c.aerodinamica
        distancia += distancia_km(desde, hasta, camion)
        desnivel += max(0.0, hasta.alt_m - desde.alt_m)

    for parada in orden:
        acumular(posicion, parada, masa)
        masa += residuo.masa_de(parada.capacidad_l)
        posicion = parada

    acumular(posicion, deposito, masa)   # regreso con la carga completa

    ralenti = len(orden) * camion.litros_por_contenedor_ralenti

    return ResultadoRuta(
        litros=rod + gra + ine + aer + ralenti,
        distancia_km=distancia,
        carga_final_kg=masa - camion.tara_kg,
        desnivel_ascendido_m=desnivel,
        litros_rodadura=rod,
        litros_gravedad=gra,
        litros_inercia=ine,
        litros_aerodinamica=aer,
        litros_ralenti=ralenti,
    )


def distancia_ruta(orden: list[Punto], deposito: Punto,
                   camion: Camion | None = None) -> float:
    """Distancia total del circuito, sin considerar consumo.

    Es la función objetivo que optimiza el software de ruteo convencional, y
    sirve aquí como punto de comparación.
    """
    camion = camion or Camion()
    total = 0.0
    posicion = deposito
    for parada in orden:
        total += distancia_km(posicion, parada, camion)
        posicion = parada
    return total + distancia_km(posicion, deposito, camion)
