# Diario de iteraciones · REINFORCE en el Snake

Grupo:
- Iñigo Fiat Sarasola
- Ainara Maroto Fernández
- Aitor de la Osa Hernando
- Antonio Cancio Sancho

**Nota sobre el historial de commits.** En el repositorio todos los commits aparecen a nombre de Iñigo porque trabajamos juntos, en clase, desde su ordenador. Las hipótesis, las predicciones, los experimentos y el análisis de cada iteración los hemos hecho entre todos los miembros del grupo, Iñigo era simplemente quien subía los cambios.

## Reglas

- Cada iteración cambia **una sola cosa** respecto a otra anterior: la observación, la recompensa, un hiperparámetro, el baseline…
- La ficha se rellena **antes de lanzar** hasta la predicción incluida. El resultado y la decisión se escriben después. Haced un commit al terminar cada iteración.
- Lanzad cada iteración con `--tag itNN_nombre`, para que tenga su propia carpeta en `logs/lab_3_3`.
- **Explorar barato**: 2 semillas y 100 000 pasos. **Confirmar caro**: solo las 2–3 configuraciones finales, con 5 semillas y 200 000 pasos.
- Una iteración que no mejora, bien analizada, vale lo mismo que una que mejora.

Iteraciones obligatorias (en el orden que queráis, salvo la primera):

1. REINFORCE con la observación original (punto de partida).
2. Al menos una observación propia.
3. Una ablación: quitar un rasgo de vuestra observación y medir cuánto aporta.
4. Con y sin baseline (confirmado con 5 semillas).
5. Comparación con A2C y PPO con vuestro diseño final (5 semillas).

## Validación en CartPole

Antes de pasar al Snake comprobamos que nuestro REINFORCE (TODO 1–5) pasa `--check` y aprende en un entorno sencillo:

```
python lab_3_3_reinforce.py --env CartPole-v1 --seeds 0 --steps 50000
```

Resultado: el retorno medio pasa de 9,4 al principio a 500 (el máximo) a los 25.000 pasos, y acaba en 480,55 a los 50.000. La implementación aprende, así que lo que pase en el Snake se deberá al diseño o a los hiperparámetros, no a un fallo del algoritmo.

---

## Iteración 1 · `it01_original`

**Hipótesis.** Empezamos con la observación que viene por defecto para tener una referencia. Mirando qué información recibe el agente (posición de la cabeza, distancia a la manzana, longitud y las últimas 30 acciones), nos da la sensación de que le falta lo más básico: saber qué tiene justo al lado. Las paredes podría deducirlas a partir de su posición, pero no lo tiene fácil, y su propio cuerpo directamente no lo ve. Además, como las acciones son absolutas, ir hacia atrás significa chocar con el cuello. Así que creemos que el problema principal va a ser que no sabe cuándo su siguiente movimiento le mata.

**Cambio.** Ninguno, es el punto de partida: observación original, recompensa sparse, sin baseline y el resto por defecto. Comando exacto:

```
python lab_3_3_reinforce.py --obs original --reward sparse --seeds 0,1 --steps 100000 --tag it01_original
```

**Predicción.** Creemos que va a comer muy poco, entre 0,1 y 1 manzanas por partida. En las diapositivas dicen que con esta observación se llega a 1–2, pero eso es con 200.000 pasos y aquí usamos la mitad. Además, en una prueba que hicimos antes con una sola semilla y 200.000 pasos nos salieron solo 0,15 manzanas, así que no esperamos mucho. También esperamos que las dos semillas den resultados bastante distintos, porque REINFORCE es muy ruidoso.

Sobre cómo acaban las partidas, apostamos a que casi todas terminan en choque, sobre todo contra la pared, y bastantes contra su cuerpo (girar hacia atrás incluido). En esa prueba anterior el retorno medio era −0,85, y con +1 por manzana y −1 por choque eso solo cuadra si casi siempre se estrella. Por hambre creemos que acabarán muy pocas, porque se morirá antes.

Si nos equivocamos y resulta que muchas acaban por hambre, querría decir que ya ha aprendido a no chocar y que lo que le cuesta es encontrar la manzana. En ese caso la siguiente iteración tendría que ir por otro lado.

**Resultado.**

| Iteración | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|
| it01_original | 0,09 | [0,07, 0,12] | 0,09 | 100 % | 0 % | 0 % |

Ha salido aún peor de lo que pensábamos: 0,09 manzanas, que es casi lo mismo que una política aleatoria (0,04). Las dos semillas se comportan de forma distinta durante el entrenamiento. La semilla 1 llegó a 0,35 a los 25.000 pasos, pero luego volvió a caer hasta 0,05, así que lo poco que aprende no lo mantiene.

Lo que más nos ha sorprendido es cómo acaban las partidas, el 100 % contra la pared y ninguna contra el cuerpo. Esperábamos bastantes choques con el cuerpo por girar hacia atrás, pero no hay ni uno. Al verlo jugar con --watch, las tres partidas acaban contra la pared sin comer nada. Nuestra interpretación es que la política, al elegir la acción más probable, casi no cambia de dirección y va recta hasta chocar. Como no gira, nunca va hacia atrás, y por eso no muere por el cuerpo.

**Decisión.** Nos quedamos con esta iteración como referencia. Los resultados apoyan la hipótesis, el agente no sabe cuándo tiene una pared delante. Aunque podría deducirlo de la posición de la cabeza, no lo consigue con este entrenamiento. En la siguiente iteración vamos a probar nuestra propia observación, con información relativa a la cabeza: dónde está la manzana, hacia dónde se mueve y si las casillas de alrededor están ocupadas. Si el problema es la falta de información sobre lo que tiene al lado, debería dejar de chocar tanto contra la pared y empezar a comer.

---

## Iteración 2 · `it02_obs_propia`

**Hipótesis.** En la it01 el 100 % de las partidas acabó contra la pared y, al verlo jugar, iba recto hasta chocar. Creemos que el problema es que la observación original no le dice qué tiene alrededor, tendría que deducir dónde están las paredes a partir de su posición, y no lo consigue. Si le damos directamente esa información, debería aprender a esquivar las paredes bastante rápido y, con eso, empezar a buscar la manzana.

**Cambio.** Pasamos de la observación original a la nuestra (`--obs custom`), con 10 valores, todos relativos a la cabeza:
- Posición de la manzana respecto a la cabeza (dx, dy), normalizada a [−1, 1]. (2 valores)
- Dirección actual en one-hot. (4 valores)
- Para cada una de las 4 direcciones, si la casilla de al lado está ocupada (pared o cuerpo). (4 valores) Es un **rasgo calculado**: describe el estado de las casillas vecinas, no recomienda ninguna acción ni hace ninguna búsqueda, así que cumple la regla del enunciado.

Todo lo demás igual que en la it01 (recompensa sparse, sin baseline, hiperparámetros por defecto).

```
python lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it02_obs_propia
```

**Predicción.** Esperamos una mejora grande, entre 3 y 8 manzanas por partida. En las diapositivas dicen que con una buena observación se pasa de 10, pero con 200.000 pasos, y nosotros usamos la mitad. Lo importante para nosotros es que pase de casi 0 a varias manzanas, si eso ocurre, la hipótesis se confirma.

En cuanto a cómo acaban las partidas, creemos que va a cambiar mucho, los choques contra la pared deberían bajar muchísimo, porque ahora "ve" si tiene una pared al lado. A cambio, creemos que la mayoría acabarán contra su propio cuerpo, cuanto más come, más larga es la serpiente, y como solo ve la casilla de al lado, se puede meter en un hueco sin salida sin darse cuenta. Puede que aparezca algo de hambre si se queda dando vueltas, pero esperamos que poco, porque ahora sabe dónde está la manzana.

Si las manzanas no suben de forma clara, o sigue chocando mucho contra la pared, querría decir que el problema no era la falta de información y tendríamos que mirar hacia el algoritmo (por ejemplo, el baseline) o los hiperparámetros.

**Resultado.**

| Iteración | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|
| it01_original | 0,09 | [0,07, 0,12] | 0,09 | 100 % | 0 % | 0 % |
| it02_obs_propia | 5,77 | [2,17, 9,38] | 5,77 | 0 % | 27 % | 73 % |

La mejora es enorme: de 0,09 a 5,77 manzanas, y los intervalos de las dos iteraciones no se tocan, así que no es casualidad. Las paredes han dejado de ser un problema, 0 % de choques contra la pared, cuando antes eran el 100 %. Eso confirma que lo que le faltaba al agente era saber qué tenía alrededor.

Lo que no esperábamos es cómo acaban ahora las partidas, el 73 % por hambre y solo el 27 % contra el cuerpo. Pensábamos que el problema siguiente sería encerrarse con su propio cuerpo, pero en realidad sobrevive y no come. En el --watch las tres partidas dieron 14, 0 y 23 manzanas, la de 0 acabó por hambre, dando vueltas sin ir a por la manzana.

También se ve que el entrenamiento es inestable, la semilla 0 llegó a 18,35 manzanas a los 76.000 pasos y acabó en 8,90, y la semilla 1 se quedó en 4,45. Mucha diferencia entre semillas y dentro de la misma semilla.

**Decisión.** Nos quedamos con esta observación, es claramente mejor que la original.

Pero hay algo que todavía no sabemos. Nuestra observación tiene tres partes (dónde está la manzana, hacia dónde va y si las casillas de alrededor están ocupadas), y las hemos añadido todas a la vez. Creemos que la mejora se debe sobre todo a la tercera parte, las casillas de alrededor, porque es la que le avisa de que tiene una pared al lado. Pero no lo hemos comprobado.

Para comprobarlo, en la siguiente iteración vamos a quitar solo esa parte y dejar todo lo demás igual. Si vuelve a chocar contra la pared, sabremos que eran las casillas de alrededor las que se lo evitaban. Si no choca, nos habremos equivocado y la mejora vendrá de otra parte.

Para más adelante nos apuntamos el problema del hambre. Nuestra sospecha es que, como la evaluación elige siempre la acción más probable y la observación no tiene memoria, cuando la serpiente vuelve a una situación parecida repite lo mismo y entra en un bucle. Lo probaremos después, junto con la inestabilidad, que puede mejorar con el baseline.

---

## Iteración 3 · `it03_sin_vecinas`

**Hipótesis.** En la it02 el agente dejó de chocar contra la pared y pasó a comer casi 6 manzanas por partida. Creemos que eso se debe sobre todo a las casillas de alrededor, que son las que le avisan de que tiene algo al lado. Pero como añadimos tres partes a la vez, no lo sabemos seguro. Queremos comprobar cuánto aporta esa parte quitándola.

**Cambio.** Quitamos las casillas de alrededor de la observación (`USE_NEIGHBORS = False`). Se queda solo con la posición de la manzana respecto a la cabeza y la dirección actual: 6 valores en lugar de 10. Todo lo demás igual que en la it02.

```
python lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it03_sin_vecinas
```

**Predicción.** Esperamos que coma bastante menos que en la it02, entre 1 y 3 manzanas por partida, pero más que en la it01, porque al menos sabe dónde está la manzana.

Al pensarlo con más calma, no creemos que vuelva el 100 % de choques contra la pared de la it01. Ahora no tiene ninguna forma de saber dónde están las paredes, pero si aprende a ir directo hacia la manzana, no necesita acercarse a ellas, porque la manzana siempre está dentro del tablero. Así que esperamos que vuelvan algunos choques contra la pared, pero que la mayoría de las partidas acaben contra su propio cuerpo, no ve dónde está, y en cuanto crezca un poco se chocará consigo mismo. También esperamos menos partidas por hambre que en la it02, porque se morirá antes.

Si las manzanas apenas bajan respecto a la it02, querrá decir que las casillas de alrededor no eran tan importantes y que lo que de verdad le ayudó fue saber dónde está la manzana.

**Resultado.**

| Iteración | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|
| it01_original | 0,09 | [0,07, 0,12] | 0,09 | 100 % | 0 % | 0 % |
| it02_obs_propia | 5,77 | [2,17, 9,38] | 5,77 | 0 % | 27 % | 73 % |
| it03_sin_vecinas | 0,27 | [0,15, 0,38] | 0,27 | 0 % | 4 % | 96 % |

Sin las casillas de alrededor, el agente se hunde: pasa de 5,77 a 0,27 manzanas. Así que esa parte de la observación era la clave de la mejora de la it02.

Lo que no esperábamos es cómo acaban las partidas. Pensábamos que volvería a chocar, pero no choca nunca contra la pared y casi nunca contra su cuerpo, el 96 % de las partidas acaban por hambre. En el --watch las tres partidas acabaron igual, por hambre, con 0, 0 y 1 manzanas.

Creemos que la explicación está en la recompensa. Con la recompensa sparse, chocar cuesta −1, pero morirse de hambre cuesta 0. Para el agente, morirse de hambre es mejor que chocar. Como sin las casillas de alrededor moverse hacia la manzana es arriesgado, ha aprendido a dar vueltas sin chocar hasta que se acaba el tiempo. El retorno lo confirma, es casi igual al número de manzanas, así que casi ninguna partida recibe el −1 del choque.

**Decisión.** Volvemos a la observación completa de la it02: las casillas de alrededor son imprescindibles.

Además, esta iteración nos ha hecho ver algo importante, con la recompensa sparse, quedarse dando vueltas no tiene ningún castigo. Eso probablemente explica también por qué en la it02 el 73 % de las partidas acababan por hambre. Así que en la siguiente iteración vamos a cambiar la recompensa para que morirse de hambre deje de salir gratis, manteniendo la observación completa. Si tenemos razón, debería bajar el hambre y subir el número de manzanas.

---

## Iteración 4 · `it04_castigo_hambre`

**Hipótesis.** En la it03 vimos que, con la recompensa sparse, morirse de hambre no tiene ningún castigo (0), mientras que chocar cuesta −1. Para el agente, dar vueltas sin comer es más seguro que arriesgarse, y creemos que por eso en la it02 el 73 % de las partidas acababan por hambre. Si morirse de hambre deja de ser gratis, el agente debería dejar de quedarse dando vueltas y arriesgarse más a ir a por la manzana.

**Cambio.** Implementamos nuestra propia recompensa (TODO 7, `--reward custom`). Es igual que la sparse (+1 por manzana, −1 por chocar), con una sola diferencia, si la partida acaba por hambre, el último paso da −1 en vez de 0. Es decir, morirse de hambre cuesta lo mismo que chocar.

La observación es la completa de la it02 y el resto sigue igual. Comparamos con la it02.

```
python lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it04_castigo_hambre
```

**Predicción.** Esperamos que bajen las partidas por hambre, del 73 % de la it02 a algo como un 30–50 %, y que suban las manzanas a entre 6 y 10. Como el agente se arriesgará más, creemos que subirán los choques contra el cuerpo.

Pero no esperamos un cambio enorme, por una razón, el castigo llega al final, después de 144 pasos sin comer. Visto desde el principio de la vuelta, el agente apenas nota el castigo. Si el hambre casi no baja, sabremos que el castigo llega demasiado tarde y la siguiente idea sería repartirlo a lo largo del tiempo sin comer, en vez de darlo todo al final.

Ya no podemos comparar el retorno con las iteraciones anteriores, porque hemos cambiado la recompensa. Nos fijaremos solo en las manzanas y en cómo acaban las partidas.

**Resultado.**

| Iteración | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|
| it02_obs_propia | 5,77 | [2,17, 9,38] | 5,77 | 0 % | 27 % | 73 % |
| it04_castigo_hambre | 3,58 | [1,95, 5,20] | 3,58 | 2 % | 22 % | 77 % |

(En la tabla de diario.py pone que cambian la recompensa y el código de la observación, pero es porque compara con la it03, que tenía las casillas de alrededor quitadas. Respecto a la it02, solo cambia la recompensa.)

El castigo por hambre no ha servido de nada. Las partidas siguen acabando por hambre igual que antes (77 % frente a 73 %), y las manzanas han bajado un poco, pero los intervalos se solapan mucho, así que no podemos decir que haya empeorado: simplemente no ha cambiado nada claro. En el --watch, dos de las tres partidas acabaron por hambre (con 4 y 1 manzanas) y una contra el cuerpo (con 7).

Esto encaja con lo que nos temíamos en la predicción, el castigo llega al final, después de 144 pasos sin comer, y con γ = 0,99 eso pesa muy poco visto desde el principio (0,99^144 ≈ 0,24). El agente casi no lo nota.

Además, el entrenamiento sigue siendo muy inestable. La semilla 0 estuvo atascada en 0,30 manzanas hasta los 75.000 pasos y luego saltó a 5,25. La semilla 1 llegó a 7,65 y acabó en 3,10. Con tanta variación y solo dos semillas, es difícil ver si un cambio pequeño ayuda o no.

**Decisión.** Descartamos esta recompensa tal como está, porque no mejora respecto a la it02. Pero la idea de fondo nos sigue pareciendo buena, el problema no es castigar el hambre, sino que el castigo llega demasiado tarde. En la siguiente iteración vamos a repartir el castigo a lo largo del tiempo que pasa sin comer, en lugar de darlo todo al final, para que el agente lo note desde el principio. Si no funciona tampoco, pasaremos al baseline para atacar la inestabilidad.

---

## Iteración 5 · `it05_castigo_repartido`

**Hipótesis.** En la it04 castigamos morirse de hambre con −1, pero no cambió nada, el castigo llegaba al final, después de 144 pasos sin comer, y con γ = 0,99 eso pesa muy poco visto desde el principio. Creemos que si el agente nota el castigo desde el primer paso sin comer, aprenderá que dar vueltas le sale caro y se moverá más hacia la manzana.

**Cambio.** Cambiamos solo el momento del castigo respecto a la it04. En vez de −1 de golpe al acabar por hambre, cada paso sin comer resta un poquito (−1/144 ≈ −0,007). Si pasa los 144 pasos sin comer, el total es el mismo, −1. Comer sigue dando +1 y chocar −1. La observación es la completa y el resto sigue igual. Comparamos con la it04.

```
python lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it05_castigo_repartido
```

**Predicción.** Haciendo cuentas, visto desde el principio de un periodo sin comer, el castigo de la it04 pesaba unos −0,24 y el de ahora pesa unos −0,53, o sea, algo más del doble. Además lo nota en cada paso, no solo al final. Por eso esperamos que el hambre baje algo, del 77 % de la it04 a algo como el 50–65 %, y que las manzanas suban un poco, a entre 4 y 7.

No esperamos un cambio enorme, porque el entrenamiento es muy inestable y con dos semillas es difícil ver diferencias pequeñas. Tampoco creemos que aparezca un comportamiento raro, chocar a propósito sigue costando −1 de golpe, que es más que pasar hambre, así que no le compensa suicidarse.

Si el hambre sigue igual, querrá decir que el problema no está en la recompensa. Nuestra otra sospecha es que en la evaluación se elige siempre la acción más probable y la serpiente entra en bucles, algo que la recompensa no puede arreglar del todo. En ese caso pasaríamos al baseline para atacar la inestabilidad.

**Resultado.**

| Iteración | Recompensa | Manzanas | IC 95 % | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|
| it02_obs_propia | sparse | 5,77 | [2,17, 9,38] | 0 % | 27 % | 73 % |
| it04_castigo_hambre | castigo al final | 3,58 | [1,95, 5,20] | 2 % | 22 % | 77 % |
| it05_castigo_repartido | castigo repartido | 3,59 | [2,80, 4,38] | 4 % | 21 % | 75 % |

Repartir el castigo tampoco ha cambiado nada, mismas manzanas que en la it04 (3,59 frente a 3,58) y el mismo hambre (75 % frente a 77 %). En el --watch salieron 4, 9 y 5 manzanas, dos partidas acabaron por hambre y una contra el cuerpo. Al menos no ha aparecido ningún comportamiento raro, como chocar a propósito.

Lo que más nos llama la atención es que, con tres recompensas distintas, el hambre está siempre en torno al 75 %. Eso nos dice que el hambre no depende de la recompensa.

En la última evaluación las dos semillas llegaron a unas 7 manzanas (7,00 y 6,85), pero la tabla da 3,59 porque hace la media de las tres últimas evaluaciones. Las curvas todavía estaban subiendo al acabar, así que con 100.000 pasos parece que el agente aún no ha terminado de aprender.

**Decisión.** Descartamos la recompensa propia y volvemos a la sparse. Hemos probado dos formas de castigar el hambre y ninguna mejora respecto a la it02, así que preferimos quedarnos con la recompensa más sencilla.

Creemos que el problema del hambre está en la observación. En la evaluación la serpiente elige siempre la acción más probable, y nuestra observación no tiene memoria, no sabe cuánto tiempo lleva sin comer. Si vuelve a una situación que ya ha visto, hace exactamente lo mismo y se queda en un bucle. En la siguiente iteración vamos a añadir a la observación cuántos pasos lleva sin comer. Así la situación no se repite exactamente (ese número va cambiando) y además el agente puede aprender a actuar de otra forma cuando lleva mucho tiempo sin comer.

---

## Iteración 6 · `it06_contador_hambre`

**Hipótesis.** En las it02, it04 y it05 el hambre está siempre en torno al 75 %, aunque cambie la recompensa. Creemos que el problema está en la observación, en la evaluación la serpiente elige siempre la acción más probable, y nuestra observación no tiene memoria. Si vuelve a una situación que ya ha visto, hace exactamente lo mismo y se queda dando vueltas para siempre. Si le decimos cuánto tiempo lleva sin comer, la situación ya no se repite exactamente (ese número cambia en cada paso) y además puede aprender a cambiar de comportamiento cuando lleva mucho tiempo sin comer.

**Cambio.** Añadimos un rasgo a la observación de la it02, los pasos que lleva sin comer, divididos por el límite de hambre (144), para que quede entre 0 y 1. La observación pasa de 10 a 11 valores. Volvemos a la recompensa sparse y todo lo demás sigue igual. Comparamos con la it02.

```
python lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it06_contador_hambre
```

**Predicción.** Si tenemos razón con lo de los bucles, el hambre debería bajar bastante, del 73 % de la it02 a algo como el 30–50 %, y las manzanas subir a entre 6 y 10. Como la serpiente se moverá más y crecerá más, esperamos que suban los choques contra su cuerpo.

Tenemos una duda: con la recompensa sparse, morirse de hambre no tiene castigo. El agente solo aprenderá a usar el contador si eso le ayuda a comer más manzanas. Puede que lo ignore, y entonces no cambiaría nada.

Si el hambre sigue en torno al 75 %, querrá decir que los bucles no son la explicación o que el agente no aprende a usar el contador. En ese caso pasaríamos al baseline para atacar la inestabilidad del entrenamiento.

**Resultado.**

| Iteración | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|
| it02_obs_propia | 5,77 | [2,17, 9,38] | 5,77 | 0 % | 27 % | 73 % |
| it06_contador_hambre | 7,69 | [2,28, 13,10] | 7,69 | 2 % | 45 % | 52 % |

(La tabla de diario.py dice que cambian la recompensa y la observación porque compara con la it05. Respecto a la it02, solo hemos añadido el contador de hambre.)

Por fin el hambre se mueve, baja del 73 % al 52 %, después de tres iteraciones en las que estaba siempre en torno al 75 %. A cambio suben los choques contra su cuerpo (del 27 % al 45 %), que era lo que esperábamos. Ahora se mueve más, crece más y acaba chocándose consigo misma. Las manzanas suben de 5,77 a 7,69. En el --watch se ve claro, las tres partidas acabaron contra el cuerpo (con 5, 6 y 12 manzanas) y ninguna por hambre. Ya no se queda dando vueltas.

Los intervalos de la it02 y la it06 se solapan bastante, así que con dos semillas no podemos asegurar que sea mejor. Lo que más ensancha el intervalo es la diferencia entre semillas. La semilla 1 llegó a 13,50 manzanas y la semilla 0 se quedó en 4,25.

**Decisión.** Nos quedamos con el contador de hambre, el cambio en cómo acaban las partidas apoya la idea de los bucles, aunque la mejora en manzanas la tendremos que confirmar con cinco semillas.

Ahora el problema más evidente es la inestabilidad. Con la misma configuración, una semilla come el triple que la otra. En la siguiente iteración vamos a probar el baseline, que sirve precisamente para reducir la variabilidad del aprendizaje.

---

## Iteración 7 · `it07_baseline`

**Hipótesis.** En la it06 la misma configuración dio resultados muy distintos según la semilla: una llegó a 13,50 manzanas y la otra se quedó en 4,25. Creemos que el problema es que la señal de aprendizaje de REINFORCE es muy ruidosa. Cada acción se refuerza según el retorno de la partida entera, y ese retorno varía mucho por azar. El baseline debería reducir ese ruido, en vez de usar el retorno tal cual, usa la diferencia entre lo que pasó y lo que la red de valor esperaba desde ese estado. Así el agente aprende de si una acción salió mejor o peor de lo normal.

**Cambio.** Activamos el baseline (`--baseline`). Una segunda red estima el retorno esperado desde cada estado, y la política se entrena con la ventaja (retorno menos esa estimación). Normalizamos la ventaja, y la red de valor aprende el retorno sin normalizar. Todo lo demás igual que en la it06. Comparamos con la it06.

```
python lab_3_3_reinforce.py --obs custom --reward sparse --baseline --seeds 0,1 --steps 100000 --tag it07_baseline
```

**Predicción.** Esperamos que las dos semillas se parezcan más entre sí que en la it06, es decir, un intervalo más estrecho. En manzanas esperamos algo parecido o algo mejor, entre 7 y 12, porque con menos ruido debería aprender de forma más constante. En cómo acaban las partidas no esperamos grandes cambios respecto a la it06. El baseline cambia cómo aprende, no lo que ve, así que lo normal es que siga muriendo sobre todo contra su cuerpo.

Hay dos cosas que podrían salir distinto. La red de valor necesita tiempo para aprender, y al principio sus estimaciones serán malas, así que puede que el inicio sea más lento. Y con solo dos semillas, medir si hay menos variabilidad es difícil, puede que las dos salgan parecidas o distintas por pura casualidad. La conclusión de verdad la sacaremos con cinco semillas.

**Resultado.**

| Iteración | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|
| it06_contador_hambre | 7,69 | [2,28, 13,10] | 7,69 | 2 % | 45 % | 52 % |
| it07_baseline | 3,48 | [0,92, 6,05] | 3,48 | 2 % | 28 % | 69 % |

El baseline no ha mejorado nada, al menos con dos semillas y 100.000 pasos. Las manzanas bajan de 7,69 a 3,48, aunque los intervalos se solapan, así que tampoco podemos decir que empeore de verdad. Las dos semillas siguen siendo muy distintas: la semilla 0 se queda en 1,20 manzanas y la semilla 1 llega a 7,65. El hambre vuelve a subir al 69 %, probablemente porque el agente ha aprendido menos y se queda más veces dando vueltas. En el --watch (semilla 0) salieron 2, 0 y 0 manzanas.

Hay un detalle que encaja con lo que nos temíamos, la semilla 0 aprende muy despacio, pero sin altibajos (0,35, 0,40, 1,15, 1,20). La red de valor necesita tiempo para aprender a estimar, y al principio sus estimaciones son malas, así que es posible que con 100.000 pasos no le haya dado tiempo a ayudar.

**Decisión.** Con dos semillas tan distintas no podemos sacar una conclusión sobre el baseline. Como la comparación con y sin baseline hay que hacerla de todas formas con cinco semillas, pasamos a la fase de confirmación con nuestra mejor configuración (la de la it06): primero sin baseline y después con baseline, las dos con cinco semillas y 200.000 pasos. Así tendremos más datos y más tiempo de entrenamiento para que la red de valor pueda aprender.

---

## Iteración 8 · `it08_final_sin_baseline`

**Hipótesis.** La mejor configuración que hemos encontrado es la de la it06. Nuestra observación con el contador de hambre y la recompensa sparse. Pero solo la hemos probado con dos semillas y 100.000 pasos, y los resultados variaban muchísimo de una semilla a otra. Queremos confirmar cuánto rinde de verdad con más semillas y con el doble de entrenamiento, que es lo que pide el enunciado para sacar conclusiones.

**Cambio.** Misma configuración que la it06, pero con 5 semillas (0 a 4) y 200.000 pasos. Sin baseline. Esto nos servirá también como referencia para compararla con la versión con baseline en la siguiente iteración.

```
python lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0-4 --steps 200000 --tag it08_final_sin_baseline
```

**Predicción.** Con el doble de entrenamiento esperamos más manzanas que en la it06, una media de entre 8 y 12. En la it05 y la it06 vimos que las curvas seguían subiendo al llegar a los 100.000 pasos, así que todavía tenía margen. En las diapositivas dicen que con una buena observación se pasa de 10 en 200.000 pasos, y creemos que vamos a estar cerca.

Esperamos que las semillas sigan siendo bastante distintas entre sí, porque REINFORCE es muy inestable, alguna puede quedarse en 3 o 4 manzanas y otra pasar de 15. Por eso creemos que el intervalo de confianza será ancho, y que el IQM saldrá algo por debajo de la media si hay alguna semilla muy buena que la tira hacia arriba.

En cuanto a cómo acaban las partidas, esperamos que la mayoría acaben contra su cuerpo (alrededor de la mitad o más) y el resto por hambre, porque cuanto más come, más larga es la serpiente y más fácil es que se encierre. Contra la pared casi ninguna.

**Resultado.**

| Iteración | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|
| it06_contador_hambre | 2 | 100.000 | 7,69 | [2,28, 13,10] | 7,69 | 2 % | 45 % | 52 % |
| it08_final_sin_baseline | 5 | 200.000 | 9,00 | [5,66, 12,34] | 9,22 | 6 % | 60 % | 34 % |

Con cinco semillas y el doble de entrenamiento, nuestra configuración llega a 9 manzanas por partida de media, dentro de lo que esperábamos. Es algo menos que las más de 10 de las diapositivas, pero el intervalo llega hasta 12,34, así que no está lejos.

Las semillas siguen siendo muy distintas. En la última evaluación sacaron 8,00, 9,70, 13,30, 4,60 y 6,55 manzanas. La semilla 3 es la más llamativa, llegó a 9,60 manzanas y en la siguiente evaluación se hundió hasta 1,30, y después ya no se recuperó del todo. La semilla 1 también sube y baja mucho (llegó a 17,70 y acabó en 9,70). Es decir, el agente aprende, pero a veces una actualización le hace olvidar lo aprendido.

Nos equivocamos con el IQM. Pensábamos que una semilla muy buena inflaría la media, pero ha pasado lo contrario. Es la semilla 3, la peor, la que tira de la media hacia abajo, y por eso el IQM (9,22) sale algo por encima de la media (9,00).

Las partidas acaban sobre todo contra su cuerpo (60 %), y el hambre baja al 34 %. Como esperábamos, el límite ahora es que la serpiente crece y se encierra, porque solo ve la casilla de al lado. En el --watch (semilla 0) salieron 6, 6 y 15 manzanas, una partida acabó contra la pared y dos contra el cuerpo.

Un detalle que nos da confianza en los datos. Los primeros 100.000 pasos de las semillas 0 y 1 son idénticos a los de la it06. Con la misma semilla, el resultado se repite.

**Decisión.** Esta es nuestra configuración final sin baseline y la referencia para comparar. El problema que más se nota es la inestabilidad. Hundimientos como el de la semilla 3 tiran de la media hacia abajo. En la siguiente iteración probamos exactamente lo mismo con baseline, con cinco semillas y 200.000 pasos, para ver si ahora, con más tiempo de entrenamiento, la red de valor consigue que el aprendizaje sea más estable.

---

## Iteración 9 · `it09_final_con_baseline`

**Hipótesis.** En la it08 el agente aprende, pero de forma muy inestable. La semilla 3 llegó a 9,60 manzanas y de repente se hundió hasta 1,30, y la semilla 1 subía y bajaba mucho. Creemos que esto pasa porque la señal de aprendizaje de REINFORCE es muy ruidosa. Cada acción se refuerza con el retorno de toda la partida, que varía mucho por azar. El baseline debería suavizarlo, porque compara cada resultado con lo que se esperaba desde ese estado. En la it07 no ayudó, pero solo tenía 100.000 pasos y vimos que la red de valor tardaba en aprender. Con el doble de entrenamiento debería tener tiempo.

**Cambio.** Activamos el baseline (`--baseline`). Todo lo demás igual que en la it08. Misma observación con contador de hambre, recompensa sparse, cinco semillas y 200.000 pasos. Comparamos con la it08.

```
python lab_3_3_reinforce.py --obs custom --reward sparse --baseline --seeds 0-4 --steps 200000 --tag it09_final_con_baseline
```

**Predicción.** Hay una parte que podemos predecir casi con seguridad. Los primeros 100.000 pasos de las semillas 0 y 1 deberían ser idénticos a los de la it07, porque es la misma configuración con la misma semilla. Así que la semilla 0 empezará muy despacio (en torno a 1 manzana a los 100.000 pasos) y la semilla 1 irá bastante mejor.

Para el resto, esperamos que las curvas sean más estables que en la it08, menos hundimientos como el de la semilla 3. Por eso creemos que el intervalo de confianza saldrá más estrecho. En la media no esperamos mucha diferencia, entre 8 y 11 manzanas, porque el baseline sirve sobre todo para que el aprendizaje sea más constante, no necesariamente para llegar más lejos. Incluso podría salir algo por debajo de la it08 si la red de valor sigue tardando en aprender, como en la it07.

En cómo acaban las partidas esperamos lo mismo que en la it08, la mayoría contra el cuerpo, porque el baseline cambia cómo aprende, no lo que ve.

Si siguen apareciendo hundimientos como el de la semilla 3, querrá decir que el baseline no basta para estabilizar el aprendizaje y que el problema puede estar en el tamaño de los pasos de aprendizaje (la tasa de aprendizaje).

**Resultado.**

| Iteración | Semillas | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|
| it08_final_sin_baseline | 5 | 9,00 | [5,66, 12,34] | 9,22 | 6 % | 60 % | 34 % |
| it09_final_con_baseline | 5 | 9,44 | [4,02, 14,86] | 8,95 | 2 % | 54 % | 44 % |

Lo primero que hemos comprobado es que los primeros 100.000 pasos de las semillas 0 y 1 son exactamente iguales a los de la it07, como esperábamos. Los resultados son reproducibles.

Con cinco semillas, el baseline no cambia la media de forma apreciable, 9,44 frente a 9,00 manzanas, y los intervalos se solapan casi por completo. Lo que no se ha cumplido es lo que más esperábamos, que el aprendizaje fuera más estable. Siguen apareciendo hundimientos, la semilla 3 pasó de 7,75 a 1,95 manzanas y ya no se recuperó, la semilla 2 bajó de 4,50 a 0,75, y la semilla 0 de 5,15 a 1,35. El intervalo incluso sale más ancho que en la it08.

Lo más llamativo es lo distintas que acaban las semillas, 6,05, 18,80, 20,75, 1,70 y 6,50 manzanas en la última evaluación. Dos semillas llegan a unas 19–21 manzanas, que es lo que según las diapositivas consiguen PPO y A2C. Además, la semilla 1, una vez que aprende, se mantiene estable (18,30, 18,35, 18,80). Así que, con baseline, cuando el aprendizaje sale bien llega muy lejos, pero no evita que otras semillas se hundan. Por eso ahora el IQM (8,95) sale por debajo de la media: son las dos semillas buenas las que la suben.

Las partidas siguen acabando sobre todo contra su cuerpo (54 %). En el --watch (semilla 0) salieron 5, 2 y 12 manzanas, las tres contra el cuerpo.

**Decisión.** Con los datos de cinco semillas, no podemos decir que el baseline mejore el rendimiento medio, ni que haga el aprendizaje más estable. Los hundimientos siguen ahí, así que creemos que el problema no es solo el ruido de la señal, sino que algunos pasos de aprendizaje son demasiado grandes y hacen que la política olvide lo aprendido. Una forma de comprobarlo sería bajar la tasa de aprendizaje.

Antes de eso, hacemos la comparación con A2C y PPO, que es obligatoria, usando el mismo diseño de observación y recompensa. Así sabremos cuánto margen hay entre nuestro REINFORCE y algoritmos más avanzados con el mismo diseño.

---

## Iteración 10 · `it10_ref`

**Hipótesis.** Nuestro REINFORCE llega a unas 9 manzanas de media, pero con muchísima diferencia entre semillas, algunas llegan a 19–21 y otras se hunden y no se recuperan. Queremos saber si ese límite es del algoritmo o de nuestro diseño. PPO limita cuánto puede cambiar la política en cada actualización, y A2C usa un crítico que corrige la estimación cada pocos pasos en lugar de esperar al final de la partida. Si el problema de nuestro agente son los hundimientos, estos algoritmos deberían ser más estables con el mismo diseño.

**Cambio.** Cambiamos el algoritmo. A2C y PPO de Stable-Baselines3, con sus valores por defecto. Mismo diseño que en la it08 y la it09 (nuestra observación con el contador de hambre y la recompensa sparse), cinco semillas y 200.000 pasos. Comparamos con la it08 y la it09.

```
python lab_3_3_referencia_sb3.py --obs custom --reward sparse --seeds 0-4 --steps 200000 --tag it10_ref
```

**Predicción.** Esperamos que los dos superen a nuestro REINFORCE, sobre todo PPO, entre 12 y 20 manzanas, cerca de las 20 que dicen las diapositivas. A2C creemos que quedará algo por debajo de PPO. Más que la media, lo que esperamos es que sus semillas se parezcan mucho más entre sí, con intervalos bastante más estrechos que los de la it08 y la it09, porque deberían tener menos hundimientos.

En cómo acaban las partidas esperamos lo mismo que con nuestro agente, la mayoría contra el cuerpo, porque la observación es la misma y la serpiente sigue viendo solo la casilla de al lado. Si come más, se hará más larga y será aún más fácil que se encierre.

Si PPO y A2C se quedan también en unas 9 manzanas, querrá decir que el límite está en nuestro diseño y no en el algoritmo. Si llegan a unas 20, el diseño es bueno y lo que limita a nuestro agente es la inestabilidad de REINFORCE.

**Resultado.**

| Iteración | Algoritmo | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|
| it08_final_sin_baseline | REINFORCE | 9,00 | [5,66, 12,34] | 9,22 | 6 % | 60 % | 34 % |
| it09_final_con_baseline | REINFORCE + baseline | 9,44 | [4,02, 14,86] | 8,95 | 2 % | 54 % | 44 % |
| it10_ref_a2c | A2C | 12,88 | [11,30, 14,51] | 12,79 | 0 % | 99 % | 1 % |
| it10_ref_ppo | PPO | 22,00 | [21,12, 22,86] | 22,12 | 0 % | 100 % | 0 % |

Con exactamente el mismo diseño, PPO llega a 22 manzanas por partida y A2C a casi 13, frente a las 9 de nuestro REINFORCE. Lo más llamativo de PPO no es solo la media, sino lo constante que es: las cinco semillas acaban entre 21,55 y 22,40 manzanas, y su intervalo es muy estrecho. A2C queda en medio: también tiene algún bajón (la semilla 2 pasó de 15,25 a 7,50 manzanas), pero mucho menos que REINFORCE, y su intervalo es bastante más estrecho que el nuestro.

En la gráfica de las cuatro configuraciones se ve claro: PPO sube muy rápido (casi 13 manzanas a los 25.000 pasos) y se mantiene arriba, mientras que nuestro REINFORCE va subiendo despacio y con intervalos muy anchos. (La curva de la it08 acaba en 175.000 pasos y da 8,37 en lugar de 9,00 porque plot_results.py recorta todas las semillas al último punto común. Usamos las cifras de diario.py.)

También ha cambiado cómo acaban las partidas, con PPO el 100 % acaba contra su cuerpo y el hambre desaparece por completo. Con A2C, el 99 %.

**Decisión.** Esto responde a la pregunta de esta iteración: el diseño es bueno, porque con un algoritmo más estable llega a unas 22 manzanas, lo que dicen las diapositivas. Lo que limita a nuestro agente es la inestabilidad de REINFORCE: los hundimientos que vimos en la it08 y la it09. Encaja con nuestra sospecha de la it09: PPO limita cuánto puede cambiar la política en cada actualización, que es justo lo que creemos que le falta a nuestro REINFORCE.

Además, ahora sabemos cuál es el límite del diseño: cuando el algoritmo deja de ser un problema, la serpiente muere siempre contra su cuerpo, porque solo ve la casilla de al lado y no sabe que se está encerrando. Para mejorar más, habría que darle información de más lejos, por ejemplo cuántas casillas libres tiene en cada dirección.

---

## Iteración 11 · `it11_lr_menor`

**Hipótesis.** En la it08 y la it09 vimos hundimientos bruscos, la semilla 3 de la it08 pasó de 9,30 a 1,30 manzanas de una evaluación a la siguiente. El baseline no los evitó, pero PPO, con el mismo diseño, no los tiene. PPO limita cuánto puede cambiar la política en cada actualización, así que creemos que a nuestro REINFORCE le pasa lo contrario: algunas actualizaciones son demasiado grandes y le hacen olvidar lo aprendido. Si reducimos el tamaño de cada paso de aprendizaje, debería haber menos hundimientos.

**Cambio.** Bajamos la tasa de aprendizaje de la política a la mitad, de 0,001 a 0,0005 (`--lr 0.0005`). Todo lo demás igual que en la it08: misma observación, recompensa sparse, sin baseline, cinco semillas y 200.000 pasos. Comparamos con la it08.

```
python lab_3_3_reinforce.py --obs custom --reward sparse --lr 0.0005 --seeds 0-4 --steps 200000 --tag it11_lr_menor
```

**Por qué directamente con cinco semillas y 200.000 pasos.** Las reglas dicen que hay que explorar con 2 semillas y 100.000 pasos, pero en esta iteración hemos hecho una excepción a propósito:
- Comparamos con la it08, que tiene cinco semillas y 200.000 pasos. Para que lo único distinto sea la tasa de aprendizaje, el número de semillas y de pasos tiene que ser el mismo.
- Lo que queremos medir son los hundimientos, y en la it08 aparecieron tarde: la semilla 3 se hundió entre los 100.000 y los 125.000 pasos, y la semilla 1 bajó de 17,70 a 9,70 entre los 175.000 y los 200.000. Con 100.000 pasos no los habríamos podido ver.
- Con una tasa de aprendizaje más pequeña el agente aprende más despacio, así que con 100.000 pasos probablemente todavía no habría aprendido lo suficiente como para hundirse.
- Lo que buscamos es menos variabilidad entre semillas, y eso no se puede medir con dos: con cinco el intervalo es mucho más fiable.

**Predicción.** Esperamos curvas más suaves, con menos caídas bruscas como la de la semilla 3, y por eso un intervalo de confianza más estrecho que el de la it08.

En la media no esperamos una mejora clara, entre 7 y 10 manzanas. Con pasos más pequeños, el agente aprende más despacio, así que al principio irá por detrás de la it08, y puede que con 200.000 pasos no le dé tiempo a alcanzarla. Es decir, esperamos ganar estabilidad a cambio de velocidad.

En cómo acaban las partidas esperamos lo mismo que en la it08, la mayoría contra el cuerpo. Si alguna semilla aprende poco, puede subir algo el hambre, como pasaba en las iteraciones en las que el agente estaba menos entrenado.

Si los hundimientos siguen igual, querrá decir que no se deben al tamaño del paso, sino al ruido propio de REINFORCE. Cada actualización se basa en solo ocho partidas, y algunas pueden salir muy distintas por azar.

**Resultado.**

| Iteración | Tasa de aprendizaje | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|
| it08_final_sin_baseline | 0,001 | 9,00 | [5,66, 12,34] | 9,22 | 6 % | 60 % | 34 % |
| it11_lr_menor | 0,0005 | 5,86 | [1,84, 9,88] | 5,01 | 1 % | 30 % | 69 % |

(En la tabla de diario.py pone que cambia el algoritmo porque compara con la fila de PPO. Respecto a la it08, solo cambia la tasa de aprendizaje.)

Bajar la tasa de aprendizaje ha hecho que el agente aprenda muchísimo más despacio, más de lo que esperábamos. Durante casi todo el entrenamiento la media se queda por debajo de 2 manzanas, mientras que la it08 ya estaba en 8 a los 75.000 pasos. Al final llega a 5,86 manzanas, por debajo de la it08, y con un intervalo incluso más ancho.

Mirando cada semilla se ven dos grupos. Tres semillas (la 1, la 2 y la 3) estuvieron casi todo el entrenamiento comiendo muy poco y de repente despegaron al final, hasta 11–21 manzanas. En el --watch juegan bien, la semilla 3, por ejemplo, sacó 14, 13 y 14 manzanas. Las otras dos (la 0 y la 4) no llegaron a despegar. Acaban con menos de 2 manzanas y en el --watch casi todas sus partidas terminan por hambre. Por eso el hambre sube al 69 %.

Sobre los hundimientos, no podemos sacar una conclusión clara. No hay caídas tan fuertes como la de la semilla 3 en la it08, pero la semilla 1 sí bajó de 20,95 a 15,20 manzanas. Además, la mayoría de semillas apenas tuvieron tiempo de aprender, así que tampoco tuvieron ocasión de hundirse.

**Decisión.** Descartamos esta tasa de aprendizaje y nos quedamos con la de 0,001. Con 200.000 pasos, ir más despacio cuesta demasiado.

Esta iteración nos ha enseñado algo que no habíamos visto, la diferencia entre semillas no viene solo de los hundimientos, sino también de cuándo despega cada una. Hay una primera fase en la que el agente casi no come, y lo que tarda en salir de ella depende mucho del azar. Con una tasa más pequeña esa fase se alarga, y dos semillas ni siquiera llegaron a salir. Para comprobar si los hundimientos dependen del tamaño del paso, haría falta entrenar bastante más tiempo con esta tasa. Otra idea para reducir la variabilidad sería usar más partidas en cada actualización (--batch-episodes), para que cada paso se base en una estimación con menos ruido.

---

## Tabla resumen

Generada con `python diario.py logs/lab_3_3`. Manzanas: media de las últimas 3 evaluaciones de cada semilla. Pared/Cuerpo/Hambre: cómo acabaron esas partidas. La última columna compara cada fila con la inmediatamente anterior, no con la iteración de referencia; por eso en it04, it06 e it11 marca más cambios de los reales (lo explicamos en cada una de esas iteraciones).

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it01_original | REINFORCE | original | sparse | 2 | 100.028 | 0,09 | [0,07, 0,12] | 0,09 | 100 % | 0 % | 0 % | punto de partida |
| it02_obs_propia | REINFORCE | custom | sparse | 2 | 100.275 | 5,77 | [2,17, 9,38] | 5,77 | 0 % | 27 % | 73 % | obs |
| it03_sin_vecinas | REINFORCE | custom | sparse | 2 | 100.098 | 0,27 | [0,15, 0,38] | 0,27 | 0 % | 4 % | 96 % | código de la observación |
| it04_castigo_hambre | REINFORCE | custom | custom | 2 | 100.323 | 3,58 | [1,95, 5,20] | 3,58 | 2 % | 22 % | 77 % | recompensa, código de la observación |
| it05_castigo_repartido | REINFORCE | custom | custom | 2 | 100.085 | 3,59 | [2,80, 4,38] | 3,59 | 4 % | 21 % | 75 % | código de la recompensa |
| it06_contador_hambre | REINFORCE | custom | sparse | 2 | 100.470 | 7,69 | [2,28, 13,10] | 7,69 | 2 % | 45 % | 52 % | recompensa, código de la observación |
| it07_baseline | REINFORCE + baseline | custom | sparse | 2 | 100.036 | 3,48 | [0,92, 6,05] | 3,48 | 2 % | 28 % | 69 % | baseline |
| it08_final_sin_baseline | REINFORCE | custom | sparse | 5 | 200.086 | 9,00 | [5,66, 12,34] | 9,22 | 6 % | 60 % | 34 % | baseline, pasos |
| it09_final_con_baseline | REINFORCE + baseline | custom | sparse | 5 | 200.271 | 9,44 | [4,02, 14,86] | 8,95 | 2 % | 54 % | 44 % | baseline |
| it10_ref_a2c | A2C | custom | sparse | 5 | 200.000 | 12,88 | [11,30, 14,51] | 12,79 | 0 % | 99 % | 1 % | algoritmo |
| it10_ref_ppo | PPO | custom | sparse | 5 | 200.704 | 22,00 | [21,12, 22,86] | 22,12 | 0 % | 100 % | 0 % | algoritmo |
| it11_lr_menor | REINFORCE | custom | sparse | 5 | 200.199 | 5,86 | [1,84, 9,88] | 5,01 | 1 % | 30 % | 69 % | algoritmo |

![Comparación final](figuras/comparacion_final.png)

---

## Conclusiones

### Qué hemos conseguido

Nuestro REINFORCE ha pasado de 0,09 manzanas por partida con la observación original (prácticamente lo mismo que jugar al azar) a unas 9 manzanas con nuestra propia observación, confirmado con cinco semillas y 200.000 pasos. Con exactamente el mismo diseño, PPO llega a 22 manzanas y A2C a casi 13.

### Cómo hemos llegado hasta aquí

1. **La observación original no le dejaba ver nada a su alrededor (it01).** Todas las partidas acababan contra la pared.
2. **Nuestra observación lo solucionó (it02).** Información relativa a la cabeza: dónde está la manzana, hacia dónde va y si las casillas de al lado están ocupadas. Los choques contra la pared desaparecieron.
3. **Quitando las casillas de alrededor comprobamos que eran la clave (it03).** Sin ellas, el agente se hundía hasta 0,27 manzanas.
4. **El hambre no se arreglaba con la recompensa (it04 e it05).** Probamos a castigar el hambre de dos formas y en las dos el hambre seguía en torno al 75 %. Con tres recompensas distintas, mismo resultado: el problema no era la recompensa.
5. **Era un problema de la observación (it06).** Como la evaluación elige siempre la acción más probable y nuestra observación no tenía memoria, la serpiente podía repetir el mismo recorrido para siempre. Al añadir los pasos que lleva sin comer, el hambre bajó del 73 % al 52 %.
6. **Con y sin baseline, el mismo resultado (it07, it08 e it09).** Con cinco semillas, 9,00 frente a 9,44 manzanas, con intervalos que se solapan casi por completo.
7. **PPO demostró que el diseño era bueno (it10).** Con nuestra observación y nuestra recompensa llega a 22 manzanas en todas las semillas.
8. **Bajar la tasa de aprendizaje no ayudó (it11).** El agente aprendía tan despacio que dos semillas no llegaron a despegar en 200.000 pasos.

### Qué limita a nuestro agente

Hay dos límites distintos, y PPO nos ha ayudado a separarlos.

**El algoritmo.** REINFORCE es muy inestable. Con la misma configuración, unas semillas llegan a 19–21 manzanas y otras se quedan por debajo de 5. Hemos visto dos causas: semillas que aprenden y de repente se hunden (la semilla 3 de la it08 pasó de 9,30 a 1,30 manzanas), y semillas que tardan mucho en salir de la fase inicial en la que casi no comen (it11). PPO no tiene estos problemas, porque limita cuánto puede cambiar la política en cada actualización.

**El diseño.** Cuando el algoritmo deja de ser el problema, como pasa con PPO, el 100 % de las partidas acaba contra el cuerpo de la serpiente. Nuestra observación solo mira la casilla de al lado, así que no sabe si se está metiendo en un callejón sin salida. Cuanto más come, más larga es, y más fácil es que se encierre.

### Con y sin baseline

Con cinco semillas no hemos encontrado diferencias claras: 9,00 manzanas sin baseline y 9,44 con baseline, y los intervalos se solapan casi por completo. Esperábamos que el baseline hiciera el aprendizaje más estable, pero los hundimientos siguieron apareciendo. Lo que sí vimos es que, con baseline, las dos mejores semillas llegaron más lejos (18,80 y 20,75 manzanas), aunque otras se quedaron muy abajo. Con estos datos, no podemos afirmar que el baseline mejore el resultado medio.

### Decisiones de implementación

- **Normalización.** Antes de usar los retornos para entrenar, los ajustamos para que tengan media 0 y una escala parecida en todos los lotes. Sin baseline ajustamos los retornos, y con baseline ajustamos la ventaja (cuánto mejor o peor salió una acción de lo que se esperaba). Lo hacemos para que el agente no dé pasos de aprendizaje enormes solo porque en un lote ha comido muchas manzanas. La red de valor, en cambio, aprende los retornos tal cual, sin ajustar: si no, lo que tiene que aprender cambiaría de un lote a otro y nunca acertaría.
- **Lote.** Cada actualización usa ocho partidas. Calculamos los retornos de cada partida por separado, porque lo que pasa en una partida no tiene nada que ver con la siguiente, y luego hacemos la media sobre todos los pasos de las ocho partidas.
- **Que la política no entrene a la red de valor.** Al calcular la ventaja usamos la estimación de la red de valor como un número fijo (`detach()`). Así, cuando entrenamos la política, la red de valor no se toca. La red de valor solo aprende con su propio error: lo lejos que estuvo su estimación del retorno real.

### Terminar por choque o por hambre

Chocar es `terminated` (la partida acaba de verdad) y quedarse sin comer es `truncated` (se corta por un límite artificial).

**En REINFORCE**, las dos acaban la partida igual y el retorno se calcula solo con las recompensas recibidas. Pero con la recompensa sparse hay una diferencia importante: chocar cuesta −1 y morirse de hambre cuesta 0. Para el agente, morirse de hambre es mejor que chocar. Lo vimos claramente en la it03, sin información de lo que tenía alrededor, aprendió a dar vueltas sin chocar hasta que se acababa el tiempo (96 % hambre).

**En el baseline**, el corte por hambre hace que el retorno real sea más bajo de lo que valdría ese estado sin límite de tiempo. Si la red de valor no sabe cuánto falta para el corte, estima mal. El contador de hambre de la it06 le da esa información. Nuestra implementación no corrige la truncación de ninguna otra forma, los algoritmos que estiman el valor del estado final (bootstrapping) sí suelen tratarla aparte.

### Qué haríamos con más tiempo

- **Ver más lejos que la casilla de al lado.** Por ejemplo, cuántas casillas libres tiene en cada dirección, que el enunciado permite como rasgo calculado. Es lo que limita a PPO.
- **Más partidas por actualización** (`--batch-episodes`), para que cada paso se base en una estimación con menos ruido y haya menos hundimientos.
- **Entrenar más tiempo con la tasa de aprendizaje baja**, para comprobar si, una vez que despega, el aprendizaje es más estable.

## Uso de IA
Hemos usado Claude como apoyo, no como sustituto de nuestro trabajo. Nos ha ayudado a entender el código dado por el profesor, y en las dos primeras iteraciones lo usamos para pensar cómo funcionaba el ejercicio y cómo plantearlo. Durante el resto del trabajo, íbamos escribiendo nuestras ideas y lo que observábamos en los resultados de cada experimento, y Claude nos ayudaba a redactarlo de forma más clara.