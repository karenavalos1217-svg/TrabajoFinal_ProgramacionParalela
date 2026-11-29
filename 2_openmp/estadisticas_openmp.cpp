#include <iostream>
#include <iomanip>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

using namespace std;

int main() {
    const char* NOMBRE_ARCHIVO = "datos_10M.txt";
    const int MAX_RANGO = 1000000;
    const int NUM_HILOS = 4; // 1 hilo por núcleo físico (Intel Xeon 4 cores / 8 threads)

    omp_set_num_threads(NUM_HILOS);

    cout << "==========================================================" << endl;
    cout << "   PROBLEMA 2: ESTADISTICAS DESCRIPTIVAS CON OPENMP" << endl;
    cout << "   Karen Lizeth Avalos Oliva" << endl;
    cout << "   Oliver Daniel Chavez Torres" << endl;
    cout << "   Fernando David Ramirez Arvizu" << endl;
    cout << "==========================================================" << endl;
    cout << "[INFO] Leyendo archivo '" << NOMBRE_ARCHIVO << "'..." << endl;

    // 1. LECTURA DEL ARCHIVO (FUERA DEL CRONÓMETRO DE PROCESAMIENTO)
    FILE* archivo = fopen(NOMBRE_ARCHIVO, "r");
    if (!archivo) {
        cerr << "[ERROR] No se pudo abrir '" << NOMBRE_ARCHIVO << "'." << endl;
        return 1;
    }

    // Búfer de 8 MB para lectura rápida
    setvbuf(archivo, nullptr, _IOFBF, 8 * 1024 * 1024);

    vector<int> datos;
    datos.reserve(10000500);

    int valor;
    while (fscanf(archivo, "%d", &valor) == 1) {
        datos.push_back(valor);
    }
    fclose(archivo);

    size_t N = datos.size();
    if (N == 0) {
        cerr << "[ERROR] El archivo esta vacio." << endl;
        return 1;
    }

    cout << "[INFO] Lectura completada. Total de elementos: " << N << endl;
    cout << "[INFO] Iniciando procesamiento paralelo con " << NUM_HILOS << " hilos..." << endl;

    // =========================================================================
    // 2. INICIO DEL PROCESAMIENTO PARALELO (ÚNICO BLOQUE CRONOMETRADO)
    // =========================================================================
    double t_inicio = omp_get_wtime();

    double suma = 0.0;
    double suma_inv = 0.0;      // Para media armónica (x > 0)
    double suma_log = 0.0;      // Para media geométrica (x > 0)
    size_t count_pos = 0;       // Cantidad de elementos > 0
    int val_min = MAX_RANGO + 1;
    int val_max = -1;

    // Histogramas locales por hilo para calcular Mediana y Moda(s) en O(N)
    vector<vector<int>> hist_local(NUM_HILOS, vector<int>(MAX_RANGO + 1, 0));

    #pragma omp parallel reduction(+:suma, suma_inv, suma_log, count_pos) reduction(min:val_min) reduction(max:val_max)
    {
        int tid = omp_get_thread_num();
        int* mi_hist = hist_local[tid].data();

        #pragma omp for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            int x = datos[i];
            suma += x;

            if (x < val_min) val_min = x;
            if (x > val_max) val_max = x;

            if (x > 0) {
                suma_inv += 1.0 / static_cast<double>(x);
                suma_log += log(static_cast<double>(x));
                count_pos++;
            }

            if (x >= 0 && x <= MAX_RANGO) {
                mi_hist[x]++;
            }
        }
    }

    // Cálculo de Media Aritmética, Armónica y Geométrica
    double media = suma / static_cast<double>(N);
    double media_armonica = static_cast<double>(count_pos) / suma_inv;
    double media_geometrica = exp(suma_log / static_cast<double>(count_pos));

    // Segunda pasada paralela para Varianza Poblacional
    double suma_sq_diff = 0.0;
    #pragma omp parallel for reduction(+:suma_sq_diff) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        double diff = static_cast<double>(datos[i]) - media;
        suma_sq_diff += diff * diff;
    }

    double varianza = suma_sq_diff / static_cast<double>(N);
    double desv_estandar = sqrt(varianza);
    double coef_variacion = (desv_estandar / media) * 100.0; // En porcentaje

    // Reducción paralela del histograma global
    vector<int> hist_global(MAX_RANGO + 1, 0);
    #pragma omp parallel for schedule(static)
    for (int v = 0; v <= MAX_RANGO; ++v) {
        int total_v = 0;
        for (int t = 0; t < NUM_HILOS; ++t) {
            total_v += hist_local[t][v];
        }
        hist_global[v] = total_v;
    }

    // Cálculo de Moda(s) y Mediana a partir del histograma global
    int max_frecuencia = 0;
    for (int v = 0; v <= MAX_RANGO; ++v) {
        if (hist_global[v] > max_frecuencia) {
            max_frecuencia = hist_global[v];
        }
    }

    vector<int> modas;
    for (int v = 0; v <= MAX_RANGO; ++v) {
        if (hist_global[v] == max_frecuencia) {
            modas.push_back(v);
        }
    }

    // Mediana
    double mediana = 0.0;
    size_t pos1 = (N - 1) / 2;
    size_t pos2 = N / 2;
    size_t acumulado = 0;
    int m1 = -1, m2 = -1;

    for (int v = 0; v <= MAX_RANGO; ++v) {
        acumulado += hist_global[v];
        if (m1 == -1 && acumulado > pos1) {
            m1 = v;
        }
        if (m2 == -1 && acumulado > pos2) {
            m2 = v;
            break;
        }
    }
    mediana = (static_cast<double>(m1) + static_cast<double>(m2)) / 2.0;

    double t_fin = omp_get_wtime();
    double tiempo_procesamiento = t_fin - t_inicio;
    // =========================================================================
    // FIN DEL PROCESAMIENTO PARALELO
    // =========================================================================

    // 3. IMPRESIÓN DE RESULTADOS (FUERA DEL CRONÓMETRO)
    cout << fixed << setprecision(6);
    cout << "\n------------------- RESULTADOS OBTENIDOS -------------------" << endl;
    cout << "1. Media (promedio):          " << media << endl;
    cout << "2. Mediana:                   " << mediana << endl;
    cout << "3. Moda(s) (frec = " << max_frecuencia << "):       ";
    for (size_t i = 0; i < modas.size(); ++i) {
        cout << modas[i] << (i + 1 < modas.size() ? ", " : "");
    }
    cout << endl;
    cout << "4. Desviacion estandar:       " << desv_estandar << endl;
    cout << "5. Varianza:                  " << varianza << endl;
    cout << "6. Valor maximo:              " << val_max << endl;
    cout << "7. Valor minimo:              " << val_min << endl;
    cout << "8. Coeficiente de variacion:  " << coef_variacion << " %" << endl;
    cout << "9. Media armonica (x > 0):    " << media_armonica << endl;
    cout << "10. Media geometrica (x > 0): " << media_geometrica << endl;
    cout << "------------------------------------------------------------" << endl;
    cout << "Hilos utilizados (OpenMP):    " << NUM_HILOS << endl;
    cout << "TIEMPO DE PROCESAMIENTO:      " << tiempo_procesamiento << " segundos ("
         << tiempo_procesamiento * 1000.0 << " ms)" << endl;
    cout << "   Karen Lizeth Avalos Oliva" << endl;
    cout << "   Oliver Daniel Chavez Torres" << endl;
    cout << "   Fernando David Ramirez Arvizu" << endl;
    cout << "============================================================" << endl;

    return 0;
}
