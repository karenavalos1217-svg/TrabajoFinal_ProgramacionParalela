/*
 * Integrantes del equipo:
 * - Avalos Oliva Karen Lizeth
 * - Chavez Torres Oliver Daniel
 * - Ramirez Arvizu Fernando David
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>

#define MAX_VALOR 1000000
#define BLOCK_SIZE 256

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "Error CUDA en " << __FILE__ << ":" << __LINE__ << " -> " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// Kernel 1: Suma total, suma de logaritmos (media geométrica) y suma de inversos (media armónica)
__global__ void reduccionBasicaKernel(const int* __restrict__ d_data, size_t n,
                                      double* d_suma, double* d_suma_log,
                                      double* d_suma_inv, unsigned long long* d_ceros) {
    __shared__ double s_suma[BLOCK_SIZE];
    __shared__ double s_log[BLOCK_SIZE];
    __shared__ double s_inv[BLOCK_SIZE];
    __shared__ unsigned int s_ceros[BLOCK_SIZE];

    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    double local_suma = 0.0;
    double local_log = 0.0;
    double local_inv = 0.0;
    unsigned int local_ceros = 0;

    for (size_t i = idx; i < n; i += stride) {
        int val = d_data[i];
        local_suma += static_cast<double>(val);
        if (val > 0) {
            local_log += log(static_cast<double>(val));
            local_inv += 1.0 / static_cast<double>(val);
        } else {
            local_ceros++;
        }
    }

    s_suma[tid] = local_suma;
    s_log[tid] = local_log;
    s_inv[tid] = local_inv;
    s_ceros[tid] = local_ceros;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_suma[tid] += s_suma[tid + s];
            s_log[tid] += s_log[tid + s];
            s_inv[tid] += s_inv[tid + s];
            s_ceros[tid] += s_ceros[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_suma, s_suma[0]);
        atomicAdd(d_suma_log, s_log[0]);
        atomicAdd(d_suma_inv, s_inv[0]);
        atomicAdd(d_ceros, static_cast<unsigned long long>(s_ceros[0]));
    }
}

// Kernel 2: Suma de diferencias al cuadrado respecto a la media
__global__ void varianzaKernel(const int* __restrict__ d_data, size_t n, double media, double* d_suma_dif2) {
    __shared__ double s_dif2[BLOCK_SIZE];

    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    double local_dif2 = 0.0;
    for (size_t i = idx; i < n; i += stride) {
        double diff = static_cast<double>(d_data[i]) - media;
        local_dif2 += diff * diff;
    }

    s_dif2[tid] = local_dif2;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_dif2[tid] += s_dif2[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_suma_dif2, s_dif2[0]);
    }
}

// Kernel 3: Histograma de frecuencias en rango [0, 1,000,000]
__global__ void histogramaKernel(const int* __restrict__ d_data, size_t n, unsigned int* d_hist) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < n; i += stride) {
        int val = d_data[i];
        if (val >= 0 && val <= MAX_VALOR) {
            atomicAdd(&d_hist[val], 1);
        }
    }
}

int main() {
    std::cout << "=== INTEGRANTES DEL EQUIPO ===\n";
    std::cout << "Avalos Oliva Karen Lizeth\n";
    std::cout << "Chavez Torres Oliver Daniel\n";
    std::cout << "Ramirez Arvizu Fernando David\n\n";

    const std::string nombre_archivo = "datos_10M.txt";

    // FASE 1: LECTURA DEL ARCHIVO (EXCLUIDA DE LA MEDICIÓN DE TIEMPO)
    std::ifstream archivo(nombre_archivo);
    if (!archivo.is_open()) {
        std::cerr << "No se pudo abrir el archivo: " << nombre_archivo << std::endl;
        return EXIT_FAILURE;
    }

    std::vector<int> h_datos;
    h_datos.reserve(10500000);

    int numero;
    while (archivo >> numero) {
        h_datos.push_back(numero);
    }
    archivo.close();

    size_t n = h_datos.size();
    if (n == 0) {
        std::cerr << "El archivo esta vacio." << std::endl;
        return EXIT_FAILURE;
    }

    // Inicializar contexto CUDA y eventos de medición
    cudaFree(0); 
    cudaEvent_t start_total, stop_total, start_kernels, stop_kernels;
    CUDA_CHECK(cudaEventCreate(&start_total));
    CUDA_CHECK(cudaEventCreate(&stop_total));
    CUDA_CHECK(cudaEventCreate(&start_kernels));
    CUDA_CHECK(cudaEventCreate(&stop_kernels));

    // FASE 2: PROCESAMIENTO EN GPU (INICIA MEDICIÓN DE TIEMPO)
    CUDA_CHECK(cudaEventRecord(start_total));

    // Transferencia Host -> Device y reserva de memoria en GPU
    thrust::device_vector<int> d_datos = h_datos;
    int* raw_d_datos = thrust::raw_pointer_cast(d_datos.data());

    double *d_suma, *d_suma_log, *d_suma_inv, *d_suma_dif2;
    unsigned long long* d_ceros;
    unsigned int* d_hist;

    CUDA_CHECK(cudaMalloc(&d_suma, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_suma_log, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_suma_inv, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_suma_dif2, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ceros, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_hist, (MAX_VALOR + 1) * sizeof(unsigned int)));

    CUDA_CHECK(cudaMemset(d_suma, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_suma_log, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_suma_inv, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_suma_dif2, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_ceros, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_hist, 0, (MAX_VALOR + 1) * sizeof(unsigned int)));

    int numBlocks = std::min((n + BLOCK_SIZE - 1) / BLOCK_SIZE, static_cast<size_t>(4096));

    // Inicia medición pura de cómputo (kernels + sort)
    CUDA_CHECK(cudaEventRecord(start_kernels));

    // 1. Reducciones iniciales (Media, Geométrica, Armónica)
    reduccionBasicaKernel<<<numBlocks, BLOCK_SIZE>>>(
        raw_d_datos, n, d_suma, d_suma_log, d_suma_inv, d_ceros
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    double h_suma = 0.0, h_suma_log = 0.0, h_suma_inv = 0.0;
    unsigned long long h_ceros = 0;

    CUDA_CHECK(cudaMemcpy(&h_suma, d_suma, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_suma_log, d_suma_log, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_suma_inv, d_suma_inv, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_ceros, d_ceros, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    double media = h_suma / static_cast<double>(n);

    // 2. Varianza y Desviación Estándar
    varianzaKernel<<<numBlocks, BLOCK_SIZE>>>(raw_d_datos, n, media, d_suma_dif2);
    CUDA_CHECK(cudaDeviceSynchronize());

    double h_suma_dif2 = 0.0;
    CUDA_CHECK(cudaMemcpy(&h_suma_dif2, d_suma_dif2, sizeof(double), cudaMemcpyDeviceToHost));

    double varianza_poblacional = h_suma_dif2 / static_cast<double>(n);
    double desv_estandar = std::sqrt(varianza_poblacional);
    double coef_variacion = (desv_estandar / media) * 100.0;

    // 3. Media Geométrica y Media Armónica
    double media_geometrica = (h_ceros > 0) ? 0.0 : std::exp(h_suma_log / static_cast<double>(n));
    double media_armonica = (h_ceros > 0) ? 0.0 : (static_cast<double>(n) / h_suma_inv);

    // 4. Moda(s) mediante Histograma en GPU
    histogramaKernel<<<numBlocks, BLOCK_SIZE>>>(raw_d_datos, n, d_hist);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<unsigned int> h_hist(MAX_VALOR + 1);
    CUDA_CHECK(cudaMemcpy(h_hist.data(), d_hist, (MAX_VALOR + 1) * sizeof(unsigned int), cudaMemcpyDeviceToHost));

    unsigned int max_frecuencia = 0;
    for (int v = 0; v <= MAX_VALOR; ++v) {
        if (h_hist[v] > max_frecuencia) {
            max_frecuencia = h_hist[v];
        }
    }

    std::vector<int> modas;
    for (int v = 0; v <= MAX_VALOR; ++v) {
        if (h_hist[v] == max_frecuencia) {
            modas.push_back(v);
        }
    }

    // 5. Ordenamiento en GPU para Mínimo, Máximo y Mediana
    thrust::sort(d_datos.begin(), d_datos.end());

    int valor_minimo = d_datos.front();
    int valor_maximo = d_datos.back();
    double mediana = 0.0;
    if (n % 2 == 0) {
        mediana = (static_cast<double>(d_datos[n / 2 - 1]) + static_cast<double>(d_datos[n / 2])) / 2.0;
    } else {
        mediana = static_cast<double>(d_datos[n / 2]);
    }

    CUDA_CHECK(cudaEventRecord(stop_kernels));
    CUDA_CHECK(cudaEventSynchronize(stop_kernels));

    // FIN DE MEDICIÓN DE PROCESAMIENTO (ANTES DE IMPRIMIR)
    CUDA_CHECK(cudaEventRecord(stop_total));
    CUDA_CHECK(cudaEventSynchronize(stop_total));

    float ms_total = 0.0f, ms_kernels = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, start_total, stop_total));
    CUDA_CHECK(cudaEventElapsedTime(&ms_kernels, start_kernels, stop_kernels));

    // FASE 3: IMPRESIÓN DE RESULTADOS (EXCLUIDA DE LA MEDICIÓN DE TIEMPO)
    std::cout << "Elementos procesados:      " << n << "\n\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== RESULTADOS ESTADISTICOS (GPU CUDA) ===\n";
    std::cout << "Media (promedio):          " << media << "\n";
    std::cout << "Mediana:                   " << mediana << "\n";
    std::cout << "Moda(s) [freq = " << max_frecuencia << "]:      ";
    for (size_t i = 0; i < modas.size(); ++i) {
        std::cout << modas[i] << (i + 1 < modas.size() ? ", " : "\n");
    }
    std::cout << "Desviacion estandar:       " << desv_estandar << "\n";
    std::cout << "Varianza:                  " << varianza_poblacional << "\n";
    std::cout << "Valor maximo:              " << valor_maximo << "\n";
    std::cout << "Valor minimo:              " << valor_minimo << "\n";
    std::cout << "Coeficiente de variacion:  " << coef_variacion << " %\n";

    if (h_ceros > 0) {
        std::cout << "Media armonica:            Indefinida (existen " << h_ceros << " ceros). "
                  << "Excluyendo ceros: " << (static_cast<double>(n - h_ceros) / h_suma_inv) << "\n";
        std::cout << "Media geometrica:          0.0000 (existen " << h_ceros << " ceros). "
                  << "Excluyendo ceros: " << std::exp(h_suma_log / static_cast<double>(n - h_ceros)) << "\n";
    } else {
        std::cout << "Media armonica:            " << media_armonica << "\n";
        std::cout << "Media geometrica:          " << media_geometrica << "\n";
    }

    std::cout << "\n=== TIEMPOS DE EJECUCION (SOLO PROCESAMIENTO) ===\n";
    std::cout << "Tiempo total (incl. H2D/D2H): " << ms_total << " ms (" << ms_total / 1000.0 << " s)\n";
    std::cout << "Tiempo puro de kernels GPU:   " << ms_kernels << " ms (" << ms_kernels / 1000.0 << " s)\n";

    std::cout << "\n=== INTEGRANTES DEL EQUIPO ===\n";
    std::cout << "Avalos Oliva Karen Lizeth\n";
    std::cout << "Chavez Torres Oliver Daniel\n";
    std::cout << "Ramirez Arvizu Fernando David\n";

    // Liberar memoria y eventos
    CUDA_CHECK(cudaFree(d_suma));
    CUDA_CHECK(cudaFree(d_suma_log));
    CUDA_CHECK(cudaFree(d_suma_inv));
    CUDA_CHECK(cudaFree(d_suma_dif2));
    CUDA_CHECK(cudaFree(d_ceros));
    CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaEventDestroy(start_total));
    CUDA_CHECK(cudaEventDestroy(stop_total));
    CUDA_CHECK(cudaEventDestroy(start_kernels));
    CUDA_CHECK(cudaEventDestroy(stop_kernels));

    return 0;
}
