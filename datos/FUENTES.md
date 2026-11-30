# Procedencia de los datos

## contenerizacion.geojson

- **Fuente:** Infraestructura de Datos Espaciales para el Distrito Capital
  (IDECA), capa publicada por la Unidad Administrativa Especial de Servicios
  Públicos (UAESP) de Bogotá.
- **Contenido:** 11.167 contenedores de residuos instalados en el espacio
  público, con código interno, dirección, capacidad en litros, tipo (ordinario
  o aprovechable), fecha de vigencia y código de localidad.
- **Sistema de coordenadas:** EPSG:3857 (Web Mercator). El módulo `src/datos.py`
  lo reproyecta a EPSG:4326 para poder calcular distancias geográficas.
- **Licencia:** CC BY-SA 4.0.
- **Descarga:** portal de datos abiertos de IDECA, https://www.ideca.gov.co/

## elevaciones_todas.json

- **Fuente:** modelo digital de elevación SRTM (Shuttle Radar Topography
  Mission), consultado por coordenada y guardado en caché local.
- **Contenido:** 1.511 pares `"latitud,longitud": altitud_en_metros`.
- **Resolución:** aproximadamente 30 m horizontales; error vertical reportado
  por debajo de 16 m.
- **Cobertura:** parcial. Cubre seis localidades —Ciudad Bolívar, Rafael Uribe
  Uribe, Usaquén, San Cristóbal, Usme y Chapinero—, que son las de mayor
  pendiente de la ciudad. Los contenedores sin altitud en la caché se descartan
  explícitamente; nunca se les asigna un valor supuesto.
- **Formato de las claves:** `str(round(lat, 6)) + "," + str(round(lon, 6))`,
  lo que suprime los ceros finales. `src/datos.py` reproduce exactamente ese
  formato para reencontrar cada altitud.

## Sesgo de la muestra

Las seis localidades con datos de elevación no son una muestra aleatoria de
Bogotá: son las más empinadas. Cualquier efecto asociado a la pendiente aparece
aquí **amplificado** respecto a la ciudad completa. El README lo consigna entre
las limitaciones del trabajo.
