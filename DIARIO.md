# Diario de iteraciones · REINFORCE en el Snake

Nombre: Iñigo Fiat Sarasola
Uso de asistentes de IA (para qué y en qué partes):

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

## Tabla resumen

Generadla con `python experiments_3/diario.py logs/lab_3_3` y pegadla aquí al final.

---

## Iteración 1 · `it01_original`

**Hipótesis.** Empiezo con la observación que viene por defecto para tener una referencia. Mirando qué información recibe el agente (posición de la cabeza, distancia a la manzana, longitud y las últimas 30 acciones), me da la sensación de que le falta lo más básico: saber qué tiene justo al lado. Las paredes podría deducirlas a partir de su posición, pero no lo tiene fácil, y su propio cuerpo directamente no lo ve. Además, como las acciones son absolutas, ir hacia atrás significa chocar con el cuello. Así que creo que el problema principal va a ser que no sabe cuándo su siguiente movimiento le mata.

**Cambio.** Ninguno, es el punto de partida: observación original, recompensa sparse, sin baseline y el resto por defecto.. Comando exacto:

```
python lab_3_3_reinforce.py --obs original --reward sparse --seeds 0,1 --steps 100000 --tag it01_original
```

**Predicción** Creo que va a comer muy poco, entre 0,1 y 1 manzanas por partida. En las diapositivas dicen que con esta observación se llega a 1–2, pero eso es con 200.000 pasos y aquí uso la mitad. Además, en una prueba que hice antes con una sola semilla y 200.000 pasos me salieron solo 0,15 manzanas, así que no espero mucho. También espero que las dos semillas den resultados bastante distintos, porque REINFORCE es muy ruidoso.

Sobre cómo acaban las partidas, apuesto a que casi todas terminan en choque, sobre todo contra la pared, y bastantes contra su cuerpo (girar hacia atrás incluido). En esa prueba anterior el retorno medio era −0,85, y con +1 por manzana y −1 por choque eso solo cuadra si casi siempre se estrella. Por hambre creo que acabarán muy pocas, porque se morirá antes.

Si me equivoco y resulta que muchas acaban por hambre, querría decir que ya ha aprendido a no chocar y que lo que le cuesta es encontrar la manzana. En ese caso la siguiente iteración tendría que ir por otro lado.

**Resultado.** 
| Iteración | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|
| it01_original | 0,09 | [0,07, 0,12] | 0,09 | 100 % | 0 % | 0 % |

Ha salido aún peor de lo que pensaba: 0,09 manzanas, que es casi lo mismo que una política aleatoria (0,04). Las dos semillas se comportan de forma distinta durante el entrenamiento. La semilla 1 llegó a 0,35 a los 25.000 pasos, pero luego volvió a caer hasta 0,05, así que lo poco que aprende no lo mantiene.

Lo que más me ha sorprendido es cómo acaban las partidas, el 100 % contra la pared y ninguna contra el cuerpo. Yo esperaba bastantes choques con el cuerpo por girar hacia atrás, pero no hay ni uno. Al verlo jugar con --watch, las tres partidas acaban contra la pared sin comer nada. Mi interpretación es que la política, al elegir la acción más probable, casi no cambia de dirección y va recta hasta chocar. Como no gira, nunca va hacia atrás, y por eso no muere por el cuerpo.

**Decisión.** Me quedo con esta iteración como referencia. Los resultados apoyan la hipótesis, el agente no sabe cuándo tiene una pared delante. Aunque podría deducirlo de la posición de la cabeza, no lo consigue con este entrenamiento. En la siguiente iteración voy a probar mi propia observación, con información relativa a la cabeza: dónde está la manzana, hacia dónde se mueve y si las casillas de alrededor están ocupadas. Si el problema es la falta de información sobre lo que tiene al lado, debería dejar de chocar tanto contra la pared y empezar a comer.

---

## Iteración 2 · `it02_…`

**Hipótesis.**

**Cambio.**

```
python experiments_3/lab_3_3_reinforce.py … --tag it02_…
```

**Predicción.**

**Resultado.**

**Decisión.**

---

(Copiad la ficha para cada iteración nueva.)
