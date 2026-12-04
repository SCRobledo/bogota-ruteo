# Ruteo de recolección de residuos sensible a la topografía — Bogotá

Optimizar rutas de recolección por **consumo de combustible** en lugar de por
distancia, en una ciudad construida sobre la cordillera, y medir si vale la pena.

Respuesta corta: **sí, pero solo en algunas rutas, y el truco está en saber
cuáles.** Sobre 36 microrutas armadas con 1.116 contenedores reales del registro
público de la UAESP, reordenar por consumo ahorra en promedio **2,23 %** de
combustible [IC 95 %: 1,36 % – 3,09 %], con 34 de 36 casos favorables. Pero el
promedio esconde lo importante: en el tercio de microrutas con mayor desnivel el
ahorro es del **4,08 %**, y en el tercio más plano, del **0,63 %**. Una diferencia
de 6,5 veces, predecible de antemano.

**[Ver las 36 microrutas en el mapa →](https://scrobledo.github.io/bogota-ruteo/)**
Cada una, con las dos rutas dibujadas y el perfil de altitud de sus paradas.

![Ahorro por microruta](resultados/figuras/01-ahorro-por-microruta.png)

---

## Por qué el orden de recolección cambia el consumo

Un camión recolector sale vacío y vuelve lleno. Entre esos dos momentos su masa
crece contenedor a contenedor, y el combustible que gasta en subir una cuesta es
proporcional a la masa que lleva encima en ese momento:

```
W_gravedad = m · g · Δh
```

Como la masa cambia a lo largo del recorrido, dos órdenes distintos de las mismas
paradas pagan precios distintos por las mismas cuestas. **La distancia es
idéntica; el consumo no.** Esa asimetría es lo que un optimizador de distancia no
puede ver.

Las bajadas no devuelven nada: un camión diésel disipa en los frenos la energía
potencial que pierde. Por eso el modelo solo contabiliza ascensos.

En Bogotá hay además un hecho geográfico que decide la forma de la solución: el
relleno sanitario Doña Juana está a 2.840 m, por encima del **99,6 %** de los
contenedores. El tramo final —el único que el camión recorre con la carga
completa— es casi siempre de ascenso.

![Topografía](resultados/figuras/04-topografia.png)

### Qué estrategia descubre el optimizador

Con el depósito arriba, la regla no es la intuitiva. Un ejemplo mínimo, dos
contenedores de 2.400 L, uno a 2.600 m y otro a 2.700 m:

| Orden | Distancia | Combustible |
|---|---|---|
| Bajo → alto (termina **arriba**) | 26,524 km | **4,3763 L** |
| Alto → bajo (termina **abajo**) | 26,524 km | 4,3956 L |

Misma distancia, 0,44 % de diferencia. Terminar arriba gana porque deja el
ascenso final al relleno lo más corto posible, y ese tramo es el único que se
recorre con la carga completa. Terminar abajo obliga a subir los 240 m enteros
con el camión lleno.

Los resultados lo confirman: **en 27 de las 36 microrutas la ruta óptima en
combustible termina más alto que la óptima en distancia**, en promedio 5,6 m
por encima.

Esto invierte la intuición de "recoger primero los altos y bajar cargado", que
es la regla correcta cuando el depósito está *abajo* —un puerto, una planta en
el valle—. Con el relleno en la cima, la estrategia se da vuelta.

> Esto contradice la hipótesis con la que empezó el proyecto. Supusimos que los
> camiones *bajaban* cargados hacia el relleno. Los datos de elevación dijeron lo
> contrario, y tanto el modelo como la interpretación del resultado se
> corrigieron.

---

## El modelo físico

El consumo se descompone en cinco términos. Tres dependen de la masa y por lo
tanto del orden de recolección; dos no.

![Desglose del consumo](resultados/figuras/02-desglose-del-consumo.png)

| Término | Fórmula | ¿Depende del orden? |
|---|---|---|
| Gravedad | `m · g · Δh`, solo ascensos | **Sí** |
| Rodadura | `Crr · m · g · d` | **Sí** |
| Inercia | `½ · m · v²` por arranque | **Sí** |
| Aerodinámica | `½ · ρ · CdA · v² · d` | No |
| Ralentí | consumo × tiempo de servicio | No |

Solo el **69 %** del consumo modelado puede cambiar al reordenar. El resto es el
techo del método, y figura en el resultado en vez de quedar en una nota al pie.

### Qué *no* es este modelo

Calcula la **energía de tracción** más el ralentí de servicio: unos 10 L/100 km.
Un recolector real consume entre 40 y 60. La diferencia son las cargas auxiliares
del hidráulico de compactación, el arranque en frío, el comportamiento del
conductor y la caída de eficiencia del motor a carga parcial.

No ajustamos los parámetros para cerrar esa brecha, porque hacerlo habría
significado inventar coeficientes. En su lugar hay una prueba automática,
[`test_el_modelo_subestima_el_consumo_real_y_eso_esta_documentado`](tests/test_modelo.py),
que **falla** si alguien recalibra el modelo para igualar el consumo real sin
justificarlo.

La consecuencia hay que decirla: un 2,23 % sobre el consumo modelado es un
porcentaje **menor** sobre la factura total de combustible. El repositorio reporta
los dos denominadores por separado.

---

## El hallazgo que hace operable el método

Se probaron seis métricas como posibles predictores del ahorro. Una sobrevive.

![El predictor](resultados/figuras/03-predictor-del-ahorro.png)

| Predictor | Pearson | Spearman | p | Veredicto |
|---|---|---|---|---|
| **Rango de altitud** | +0,336 | **+0,655** | 7e-06 | **Sobrevive Bonferroni** |
| Fracción gravitatoria | −0,035 | −0,278 | 0,101 | No |
| Desnivel ascendido | +0,129 | +0,099 | 0,568 | No |
| Número de paradas | +0,212 | +0,041 | 0,815 | No |
| Carga total | +0,215 | +0,041 | 0,815 | No |
| Kilómetros de la ruta | +0,001 | +0,005 | 0,979 | No |

Dos decisiones metodológicas sostienen esa tabla:

**Corrección por comparaciones múltiples.** Con seis pruebas, la probabilidad de
que al menos una dé p < 0,05 por puro azar es del 26 %. El umbral de Bonferroni
(p < 0,0083) mantiene el error global en el 5 %. El predictor lo pasa con cuatro
órdenes de magnitud de margen.

**Correlación de rangos en lugar de lineal.** Una microruta con 392 m de desnivel
está aislada en el eje x y arrastra cualquier recta de mínimos cuadrados. Pearson
daba 0,336 y no habría sobrevivido la corrección; Spearman mide relación monótona
y da 0,655. La relación estaba; la métrica equivocada la escondía.

### La regla que se desprende

> Reordenar por consumo las microrutas cuyo **rango de altitud supere ~50 m**.
> En las planas, el esfuerzo no se paga.

---

## Honestidad sobre los límites

Lo que sigue acota lo que este trabajo puede sostener. Está arriba y no al final
porque son las preguntas que haría cualquiera que evalúe el resultado en serio.

1. **Las microrutas no son las del operador.** Son agrupaciones por cercanía
   respetando la capacidad del camión. El esquema real de rutas de los
   concesionarios no es público al nivel de secuencia de contenedores. Esto mide
   cuánto cambiaría el consumo al reordenar agrupaciones plausibles, no cuánto
   ahorraría un operador sobre sus rutas actuales, que podrían estar mejor o peor
   ordenadas que el punto de partida de aquí.

2. **El nivel de llenado es un supuesto.** Se asume 75 % y densidad de 180 kg/m³.
   Sin telemetría en los contenedores, es el eslabón más débil de la cadena.

3. **Las distancias son en línea recta × 1,35.** No hay malla vial, ni sentidos de
   circulación, ni giros prohibidos.

4. **No hay tráfico ni ventanas horarias.** La recolección en Bogotá es
   mayormente nocturna, lo que atenúa el problema, pero no lo elimina.

5. **Un solo depósito.** Doña Juana, sin estaciones de transferencia.

6. **Las seis localidades no son una muestra aleatoria.** Son aquellas con datos
   de elevación disponibles, y son las de mayor pendiente de la ciudad. El
   resultado está sesgado **hacia arriba**: en el occidente plano el ahorro sería
   menor.

### Un error que cometimos y cómo se corrigió

Una versión temprana de este análisis, con 26 microrutas de una sola localidad,
encontró una correlación de **r = 0,879** entre desnivel y ahorro. Un número
espectacular. Al ampliar a 84 microrutas de seis localidades, la misma
correlación cayó a **r = 0,198**.

Era un artefacto del tamaño de muestra. Si se hubiera publicado, el primero que
intentara replicarlo lo habría refutado. De ahí que todo lo que este repositorio
reporta venga con intervalo de confianza, prueba de significancia, remuestreo
bootstrap y corrección por comparaciones múltiples.

---

## ¿Cuánto dinero es?

Para una flota hipotética de 50 camiones, dos microrutas por turno, 300 días al
año, el ahorro modelado es de aproximadamente **22 millones de pesos anuales**.

Es poco. No justifica comprar un software. Y aplicar el tamizaje por desnivel
—reordenar solo donde rinde— mejora la relación esfuerzo/beneficio pero no cambia
el orden de magnitud.

Esa conclusión es parte del resultado. Un trabajo que midiera lo mismo y
concluyera que hay un negocio estaría midiendo mal.

Dónde sí podría cambiar la cuenta:

- Flotas mayores, o ciudades con más pendiente que Bogotá.
- Combinar el criterio con el de tiempo, donde ya hay operación real que optimizar.
- El valor del método está menos en el ahorro directo que en demostrar que el
  criterio de optimización estándar deja algo sobre la mesa en terreno montañoso.

---

## Reproducir el experimento

Requiere Python 3.11 o superior. Los datos están incluidos; no hace falta
descargar nada.

```bash
git clone <este-repositorio>
cd bogota-ruteo

python -m pytest tests/ -v        # 100 pruebas
python src/experimento.py         # ~7 minutos, escribe resultados/experimento.json
python src/figuras.py             # regenera las cuatro figuras
python src/exportar_demo.py       # regenera los datos del demo web
```

Todos los algoritmos estocásticos tienen la semilla fija. **Dos corridas producen
números idénticos**; si no lo hicieran, las cifras publicadas no serían
verificables.

---

## Estructura

```
src/
  modelo.py        Modelo físico: Haversine, cinco términos de consumo
  datos.py         Carga de GeoJSON, reproyección EPSG:3857 → 4326, altitudes
  microrutas.py    Agrupamiento de contenedores por capacidad del camión
  optimizar.py     Fuerza bruta, vecino más cercano, 2-opt, algoritmo genético
  estadistica.py   IC, prueba de signos, bootstrap, Pearson, Spearman
  experimento.py   El experimento completo
  figuras.py       Las cuatro figuras
  exportar_demo.py Vuelca los resultados al formato del demo web

tests/             100 pruebas
datos/             Contenerización (IDECA/UAESP) y altitudes (SRTM)
resultados/        experimento.json y figuras/
docs/              El demo web que publica GitHub Pages
```

### Sobre los algoritmos

Ordenar n paradas minimizando un costo es el problema del agente viajero,
NP-difícil. El módulo `optimizar.py` implementa cuatro enfoques, y lo que los
distingue de una implementación cualquiera de TSP es que **la función de costo es
un parámetro**: el mismo algoritmo genético minimiza kilómetros o litros sin
cambiar una línea. Eso es lo que permite comparar ambos criterios sobre las
mismas paradas.

El algoritmo genético usa Order Crossover, mutación por intercambio e inversión,
selección por torneo, elitismo y parada temprana. Está validado contra la fuerza
bruta: **con 7 paradas encuentra el óptimo global en las cinco instancias
probadas y con las dos funciones de costo**, lo que hace falsable cualquier
afirmación sobre el ahorro medido.

Un detalle que costó encontrar: la fuerza bruta enumera las n! permutaciones y no
las (n−1)! habituales. La optimización clásica fija una parada porque en un
circuito simétrico las rotaciones cuestan lo mismo — aquí no, porque el camión se
va cargando y la posición absoluta de cada parada importa. Se detectó porque el
genético encontraba rutas más baratas que el supuesto óptimo exacto, algo
imposible si el óptimo está bien calculado.

---

## Datos

| Fuente | Contenido | Licencia |
|---|---|---|
| [IDECA](https://www.ideca.gov.co/) — UAESP | 11.167 contenedores: ubicación, capacidad, tipo | CC BY-SA 4.0 |
| SRTM | Altitud por coordenada, resolución ~30 m | Dominio público |

De los 11.167 contenedores del registro, 2.018 tienen altitud en la caché local.
Tras excluir los de material aprovechable —que recoge un operador distinto, con
otra flota y otro destino— quedan 1.118 en las seis localidades analizadas. De
esos, **1.116 entran en el experimento**: dos quedaron sueltos en grupos de menos
de seis paradas, que no representan una microruta real y se descartan.

---

## Sobre la autoría

Este proyecto se desarrolló con asistencia de IA, y los commits lo declaran.

**Lo que puse yo:** el problema y por qué importa, el conocimiento del contexto
—que Doña Juana está por encima de la ciudad, que la recolección es nocturna,
que los operadores reales son cinco concesionarios y no la Alcaldía—, la
búsqueda y validación de los datos públicos, y las decisiones sobre qué se podía
afirmar y qué no.

**Lo que la herramienta aceleró:** escribir el código, las pruebas y esta
documentación.

Lo declaro porque este trabajo trata justamente de no reportar más de lo que los
datos sostienen. Ocultar cómo se construyó sería incoherente con eso.

---

## Licencia

MIT para el código. Los datos de contenerización conservan su licencia CC BY-SA 4.0.
