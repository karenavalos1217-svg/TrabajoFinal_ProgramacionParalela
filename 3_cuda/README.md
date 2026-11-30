# Implementación Paralela en GPU con CUDA (`3_cuda`)

Cálculo de medidas estadísticas descriptivas sobre un conjunto de más de 10,000,000 de números enteros en el rango $0 a 1,000,000$ mediante programación paralela en GPU utilizando CUDA C++ y la biblioteca Thrust.

## Integrantes del equipo
* Avalos Oliva Karen Lizeth
* Chavez Torres Oliver Daniel
* Ramirez Arvizu Fernando David

## Hardware y entorno de prueba (Google Colab)
* **GPU:** NVIDIA Tesla T4 (15,360 MiB VRAM, Compute Capability 7.5 / arquitectura Turing)
* **CPU (Host):** Intel Xeon @ 2.00 GHz (2 vCPUs)
* **Memoria RAM:** 12 GiB
* **Configuración de ejecución CUDA:** 1 GPU, 1 proceso host, 4,096 bloques con 256 hilos por bloque (1,048,576 hilos paralelos mediante bucles *grid-stride*).

## Requisitos previos
* Compilador `nvcc` (NVIDIA CUDA Toolkit).
* Tarjeta gráfica NVIDIA compatible (ajustar bandera `-arch=sm_XX` según la arquitectura de la GPU; para Tesla T4 usar `sm_75`).
* Archivo de entrada `datos_10M.txt` ubicado en el mismo directorio que el ejecutable.

## Instrucciones de compilación y ejecución

### 1. En Google Colab
1. Activar la aceleración por GPU en el menú: **Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU T4**.
2. Subir los archivos `estadisticas_cuda.cu` y `datos_10M.txt` al directorio de trabajo (`/content/`).
3. Ejecutar los siguientes comandos en una celda de código:
!nvcc -O3 -arch=sm_75 estadisticas_cuda.cu -o estadisticas_cuda
!./estadisticas_cuda

```bash
!nvcc -O3 -arch=sm_75 estadisticas_cuda.cu -o estadisticas_cuda
!./estadisticas_cuda
