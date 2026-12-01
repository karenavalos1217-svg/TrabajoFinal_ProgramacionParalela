Trabajo final: Programación Paralela
Programación Paralela
Profesor: José Navarro Ríos

Problema

Problema 2: Estadísticas descriptivas de un arreglo. Se procesa un archivo de texto con 10,000,500 enteros aleatorios en el rango [0, 1,000,000] y se calculan: media, mediana, moda(s), desviación estándar, varianza, valor máximo, valor mínimo, coeficiente de variación, media armónica y media geométrica.

El tiempo de ejecución mide solo el procesamiento (sin lectura del archivo ni impresión de resultados).

Integrantes (Equipo 2)
Avalos Oliva Karen Lizeth
Chávez Torres Oliver Daniel
Ramírez Arvizu Fernando David
Reglas matemáticas comunes
N = 10,000,500 datos enteros en [0, 1,000,000].
Media armónica y geométrica: se excluyen los ceros (solo valores positivos).
Media geométrica: G = exp( (1/N_pos) · Σ ln(xᵢ) ).
Varianza poblacional (se divide entre N). Desviación estándar = √varianza.
Coeficiente de variación = (desviación estándar / media) · 100.
Mediana y moda con histograma de 1,000,001 posiciones. Con N par, la mediana es el promedio de los datos en las posiciones N/2 y N/2 + 1.
Estructura del repositorio
Carpeta o archivo	Contenido	Responsable
estadisticas_secuencial.c	Versión secuencial en C (referencia)	Karen
2_openmp/	Versión OpenMP	Oliver
3_cuda/	Versión CUDA	Fernando
4_mpi/	Versión MPI distribuida	Todo el equipo
Archivo de datos

El archivo datos_10M.txt (un número por línea, unos 77 MB) no está en el repositorio por su tamaño.

Todas las implementaciones usan el mismo archivo.

Cómo compilar y ejecutar
Secuencial (estadisticas_secuencial.c)

Visual Studio 2022 (Release, x64) con datos_10M.txt en la carpeta del proyecto, o con gcc:

gcc -O2 -o estadisticas estadisticas_secuencial.c -lm
./estadisticas datos_10M.txt
MPI distribuida (4_mpi/)

El programa es mpi_stats.c. prueba_mpi.c es solo una prueba para comprobar que las computadoras se comunican.

Cómo funciona

El rank 0 (maestro) lee datos_10M.txt, manda los datos a los trabajadores por la red y junta los resultados. No calcula estadísticas sobre los datos.
Cada trabajador (ranks 1 en adelante) recibe una parte de los datos y calcula sumas parciales, mínimo, máximo y un histograma, que regresa al maestro.
La mediana y la moda se sacan del histograma ya sumado, sin ordenar los datos.
El tiempo medido incluye el envío por la red, el cálculo y la unión de resultados. No incluye la lectura del archivo ni la impresión.

Requisitos

Windows con Microsoft MPI 10.1.12498.52 en todas las computadoras
Visual Studio 2022 (compilador x64)
El mismo mpi_stats.exe en la misma carpeta (nosotros usamos C:\MPI_Equipo6) de cada computadora
Un usuario local con la misma contraseña en todas (nosotros usamos mpiuser) y el servicio MSMPILaunchSvc activo
El archivo datos_10M.txt solo en la computadora del maestro

Compilar (desde "x64 Native Tools Command Prompt for VS 2022"):

cd /d C:\MPI_Equipo6
cl /O2 /I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" mpi_stats.c /link /LIBPATH:"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64" msmpi.lib

Ejecutar (desde la computadora del maestro, con el usuario compartido; cada equipo lleva su nombre o su IP y un 1 para un proceso por computadora):

mpiexec -hosts 3 MAESTRO 1 TRABAJADOR1 1 IP_TRABAJADOR2 1 C:\MPI_Equipo6\mpi_stats.exe C:\MPI_Equipo6\datos_10M.txt

En nuestra corrida usamos la IP del tercer equipo porque su nombre no se resolvía desde el maestro.

Resultado de nuestra corrida: 3 procesos en 3 computadoras, N = 10,000,500 y un tiempo de 19.347173 s. Los trabajadores calcularon su parte en 0.087 s y 0.134 s; casi todo el tiempo fue pasar los datos por la red.

OpenMP (2_openmp/)

El programa es estadisticas_openmp.cpp. Usa 4 hilos (uno por núcleo físico del equipo donde se corrió) con #pragma omp parallel for y reduction. Cada hilo arma su propio histograma para la mediana y la moda.

Se compiló en Code::Blocks 25.03 con GCC y las banderas -fopenmp -O3. También se puede compilar desde la terminal, con datos_10M.txt en la misma carpeta:

g++ -fopenmp -O3 -o estadisticas_openmp estadisticas_openmp.cpp
estadisticas_openmp

El programa muestra los 10 resultados y el tiempo de procesamiento (sin lectura del archivo).

CUDA (3_cuda/)

El programa es estadisticas_cuda.cu. Se corrió en Google Colab con una GPU NVIDIA Tesla T4, con 4,096 bloques de 256 hilos. Hay más detalles en 3_cuda/README.md.

Pasos en Colab, después de subir datos_10M.txt y estadisticas_cuda.cu al entorno:

!nvcc -O3 -arch=sm_75 estadisticas_cuda.cu -o estadisticas_cuda
!./estadisticas_cuda

El programa muestra los resultados y dos tiempos: el total (con las copias de datos a la GPU y de regreso) y el tiempo de los kernels.


## Videos (YouTube)

Video Secuencial (YouTube)	https://youtu.be/g5x_91n4bmQ 
Video OpenMP (YouTube)	https://youtu.be/kNokdT9zhNE 
Video MPI (YouTube)	https://youtu.be/Ab262MziZxU 
Video CUDA (YouTube)	https://youtu.be/RWERUZ7hoAs 
