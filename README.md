# Estimación de la temperatura crítica del modelo Ising mediante redes neuronales convolucionales

## Descripción

Este proyecto estudia la transición de fase ferromagnética del modelo Ising bidimensional utilizando simulaciones Monte Carlo y aprendizaje profundo.

Las configuraciones microscópicas del sistema se generan mediante el algoritmo de Metropolis y posteriormente se emplean para entrenar una red neuronal convolucional (CNN) capaz de distinguir entre las fases ordenada y desordenada. Finalmente, la red se utiliza para inferir una temperatura crítica efectiva a partir de la probabilidad de clasificación de las configuraciones.

---

## Objetivos

* Implementar el modelo Ising 2D con condiciones periódicas.
* Generar configuraciones térmicas mediante Monte Carlo.
* Validar físicamente la simulación mediante observables termodinámicos.
* Entrenar una CNN para clasificar fases magnéticas.
* Comparar la estimación de la temperatura crítica obtenida mediante la CNN con métodos tradicionales de física estadística.

---

## Metodología

### Simulación Monte Carlo

Se implementó el algoritmo de Metropolis para una red cuadrada con interacción entre primeros vecinos:

$$
H = -J \sum_{\langle i,j \rangle} s_i s_j
$$

Se estudiaron tamaños de red:

* L = 8
* L = 15
* L = 20

---

### Validación física

Se calcularon los siguientes observables:

* Magnetización
* Energía interna
* Susceptibilidad magnética
* Acumulante de Binder

Los resultados reproducen cualitativamente el comportamiento esperado alrededor de la transición de fase.

---

### Red neuronal convolucional

La arquitectura utilizada consiste en:

Input → Conv(16) → Conv(16) → MaxPool → Conv(32) → Conv(32) → MaxPool → Conv(64) → AdaptiveAvgPool → Linear(64→2)

La red se entrenó para clasificar configuraciones en:

* Fase ordenada
* Fase desordenada

---

## Resultados

### Desempeño del clasificador

* Accuracy de prueba: 93.9 %
* F1-score: 0.94

Matriz de confusión:

|             | Pred. Ordenada | Pred. Desordenada |
| ----------- | -------------- | ----------------- |
| Ordenada    | 69             | 4                 |
| Desordenada | 5              | 70                |

---

### Temperatura crítica estimada mediante CNN

| L  | Tc_CNN |
| -- | ------ |
| 8  | 2.0987 |
| 15 | 2.0132 |
| 20 | 2.1371 |

Valor exacto de Onsager:

$$
T_c = \frac{2}{\ln(1+\sqrt{2})} \approx 2.269
$$

---

## Estructura del repositorio

```text
scripts/
notebooks/
models/
results/
reports/
```

---

## Reproducibilidad

Instalar dependencias:

```bash
pip install -r requirements.txt
```

Generar datasets:

```bash
python scripts/generate_ising_dataset.py
python scripts/generate_critical_configs.py
```

Calcular observables:

```bash
python scripts/compute_observables_from_dataset.py
```

---

## Trabajo futuro

* Implementar el algoritmo de Wolff.
* Realizar análisis de escalamiento de tamaño finito.
* Considerar tamaños de red mayores.
* Comparar arquitecturas neuronales alternativas.
* Considerar otras geometrías para la red como hexagonal o triángular

---

## Autor

Santiago Londoño Álvarez

Proyecto académico de Física Computacional.
