# Trabajo final: Programación Paralela

**Universidad de Guadalajara · Centro Universitario de Tonalá**
Materia: Programación Paralela (grupo 2026B_IH067_PP_M) · Profesor: José Navarro Ríos

## Problema

**Problema 2: Estadísticas descriptivas de un arreglo.**
Se procesa un archivo de texto con 10,000,500 enteros aleatorios en el rango [0, 1,000,000] y se calculan: media, mediana, moda(s), desviación estándar, varianza, valor máximo, valor mínimo, coeficiente de variación, media armónica y media geométrica.

El tiempo de ejecución mide solo el procesamiento (sin lectura del archivo ni impresión de resultados).

## Integrantes (Equipo 2)

- Avalos Oliva Karen Lizeth
- Chávez Torres Oliver Daniel
- Ramírez Arvizu Fernando David

## Reglas matemáticas comunes

- N = 10,000,500 datos enteros en [0, 1,000,000].
- Media armónica y geométrica: se excluyen los ceros (solo valores positivos).
- Media geométrica: G = exp( (1/N_pos) · Σ ln(xᵢ) ).
- Varianza poblacional (se divide entre N). Desviación estándar = √varianza.
- Coeficiente de variación = (desviación estándar / media) · 100.
- Mediana y moda con histograma de 1,000,001 posiciones. Con N par, la mediana es el promedio de los datos en las posiciones N/2 y N/2 + 1.

## Estructura del repositorio

| Carpeta | Contenido | Responsable |
|---|---|---|
| `1_secuencial/` | Versión secuencial en C (referencia) | Karen |
| `2_openmp/` | Versión OpenMP | Oliver |
| `3_mpi/` | Versión MPI distribuida | Todo el equipo |
| `4_cuda/` | Versión CUDA | Fernando |
| `generador/` | Generador del archivo de datos | Karen |

## Archivo de datos

El archivo `datos_10M.txt` (un número por línea, unos 77 MB) **no está en el repositorio** por su tamaño.
Enlace de descarga: _[pendiente]_

Todas las implementaciones usan el mismo archivo. Si se quiere generar otro, compilar `generador/generador_datos.c` y ejecutarlo con: `generador_datos datos_10M.txt 2026`.

## Cómo compilar y ejecutar

### Secuencial (`1_secuencial/`)

Visual Studio 2022 (Release, x64) con `datos_10M.txt` en la carpeta del proyecto, o con gcc:

```
gcc -O2 -o estadisticas estadisticas_secuencial.c -lm
./estadisticas datos_10M.txt
```

### OpenMP, MPI y CUDA

_[Pendiente: cada responsable agrega aquí sus instrucciones.]_

## Videos (YouTube)

- Secuencial: _[pendiente]_
- OpenMP: _[pendiente]_
- MPI: _[pendiente]_
- CUDA: _[pendiente]_
