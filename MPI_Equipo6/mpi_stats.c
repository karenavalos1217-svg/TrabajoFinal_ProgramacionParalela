/*
 * Trabajo final - Programacion Paralela
 * Problema 2: Estadisticas descriptivas de un arreglo  -  version MPI (MS-MPI)
 *
 * Arquitectura:
 *   Rank 0      = MAESTRO: lee el archivo, reparte el arreglo por la RED,
 *                 recibe resultados parciales y calcula los resultados finales.
 *                 (El maestro NO procesa datos: 0 % local, 100 % red.)
 *   Rank 1..N-1 = TRABAJADORES: reciben su pedazo, calculan sumas parciales
 *                 e histograma, y lo regresan al maestro.
 *
 * Reglas acordadas:
 *   - Enteros en [0, 1,000,000]
 *   - Media armonica y geometrica solo con valores positivos (> 0)
 *   - Varianza poblacional (/N)
 *   - Mediana y moda a partir de un histograma de 1,000,001 posiciones
 *   - El tiempo mide SOLO el procesamiento (envio por red + calculo + union
 *     de resultados). No incluye lectura del archivo ni impresion.
 *
 * Uso:  mpiexec -hosts 3 PC1 1 PC2 1 PC3 1 mpi_stats.exe C:\MPI_Equipo6\datos_10M.txt
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <mpi.h>

#define MAXV   1000000
#define NH     (MAXV + 1)
#define NST    9          /* doubles que manda cada trabajador */
#define MAXMODAS 64

/*  Lectura del archivo (solo el maestro)  */
static int *leer_archivo(const char *ruta, long long *n)
{
    FILE *f = fopen(ruta, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long long tam = _ftelli64(f);
    fseek(f, 0, SEEK_SET);

    char *buf = (char *)malloc((size_t)tam + 1);
    int *a = (int *)malloc(((size_t)tam / 2 + 2) * sizeof(int));
    if (!buf || !a) { fclose(f); return NULL; }
    size_t leidos = fread(buf, 1, (size_t)tam, f);
    buf[leidos] = '\0';
    fclose(f);

    long long cnt = 0;
    int en_numero = 0;
    int val = 0;
    for (size_t i = 0; i <= leidos; i++) {
        char c = buf[i];
        if (c >= '0' && c <= '9') {
            val = en_numero ? val * 10 + (c - '0') : (c - '0');
            en_numero = 1;
            if (val > MAXV) {           /* validacion de rango */
                printf("Error: valor fuera de rango (> %d) cerca del dato #%lld.\n", MAXV, cnt + 1);
                free(buf); free(a);
                return NULL;
            }
        } else if (c == '-') {
            printf("Error: se encontro un valor negativo cerca del dato #%lld.\n", cnt + 1);
            free(buf); free(a);
            return NULL;
        } else if (en_numero) {
            a[cnt++] = val;
            en_numero = 0;
        }
    }
    free(buf);
    *n = cnt;
    return a;
}

/*  Trabajo de cada trabajador  */
static void procesar(const int *a, int n, double *st, unsigned int *hist)
{
    memset(hist, 0, NH * sizeof(unsigned int));
    unsigned long long suma = 0, sumsq = 0;
    double sinv = 0.0, slog = 0.0;
    long long pos = 0;
    int mn = INT_MAX, mx = -1;

    for (int i = 0; i < n; i++) {
        int v = a[i];
        hist[v]++;
        suma += (unsigned long long)v;
        sumsq += (unsigned long long)v * (unsigned long long)v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        if (v > 0) { sinv += 1.0 / v; slog += log((double)v); pos++; }
    }
    st[0] = (double)n;
    st[1] = (double)suma;
    st[2] = (double)sumsq;
    st[3] = sinv;
    st[4] = slog;
    st[5] = (double)pos;
    st[6] = (double)mn;
    st[7] = (double)mx;
    /* st[8] (tiempo local) lo llena el llamador */
}

/* Valor del elemento en la posicion k (0-indexada) del arreglo ordenado */
static int valor_en(const unsigned int *h, long long k)
{
    long long ac = 0;
    for (int v = 0; v < NH; v++) {
        ac += h[v];
        if (ac > k) return v;
    }
    return -1;
}

int main(int argc, char **argv)
{
    int rank, size;
    char host[MPI_MAX_PROCESSOR_NAME];
    int hlen;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &hlen);

    if (size < 2) {
        if (rank == 0) printf("Se necesitan al menos 2 procesos (1 maestro + trabajadores).\n");
        MPI_Finalize();
        return 1;
    }
    int nw = size - 1;   /* numero de trabajadores */

    int *datos = NULL;
    long long N = 0;
    int error = 0;

    /*  Lectura (fuera del tiempo medido)  */
    if (rank == 0) {
        if (argc < 2) {
            printf("Uso: mpi_stats.exe <ruta_archivo_datos>\n");
            error = 1;
        } else {
            printf("Leyendo archivo: %s ...\n", argv[1]);
            datos = leer_archivo(argv[1], &N);
            if (!datos || N == 0) { printf("No se pudo leer el archivo.\n"); error = 1; }
            else printf("Datos leidos: %lld valores.\n\n", N);
        }
        fflush(stdout);
    }
    MPI_Bcast(&error, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (error) { MPI_Finalize(); return 1; }

    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0) {
        /*  MAESTRO  */
        double *st_w = (double *)malloc(NST * sizeof(double));
        unsigned int *hist_tot = (unsigned int *)calloc(NH, sizeof(unsigned int));
        unsigned int *hist_w = (unsigned int *)malloc(NH * sizeof(unsigned int));
        char nombres[64][MPI_MAX_PROCESSOR_NAME];
        double t_local[64];
        long long cnt_w[64];

        double tot_n = 0, tot_sum = 0, tot_sq = 0, tot_inv = 0, tot_log = 0, tot_pos = 0;
        double gmin = 1e18, gmax = -1;

        double t0 = MPI_Wtime();

        /* 1) Repartir datos por la red */
        for (int w = 1; w <= nw; w++) {
            long long ini = N * (w - 1) / nw;
            long long fin = N * w / nw;
            int cnt = (int)(fin - ini);
            cnt_w[w] = cnt;
            MPI_Send(&cnt, 1, MPI_INT, w, 0, MPI_COMM_WORLD);
            MPI_Send(datos + ini, cnt, MPI_INT, w, 1, MPI_COMM_WORLD);
        }

        /* 2) Recibir resultados parciales y unirlos */
        for (int w = 1; w <= nw; w++) {
            MPI_Recv(st_w, NST, MPI_DOUBLE, w, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(hist_w, NH, MPI_UNSIGNED, w, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(nombres[w], MPI_MAX_PROCESSOR_NAME, MPI_CHAR, w, 4, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            tot_n += st_w[0]; tot_sum += st_w[1]; tot_sq += st_w[2];
            tot_inv += st_w[3]; tot_log += st_w[4]; tot_pos += st_w[5];
            if (st_w[6] < gmin) gmin = st_w[6];
            if (st_w[7] > gmax) gmax = st_w[7];
            t_local[w] = st_w[8];
            for (int v = 0; v < NH; v++) hist_tot[v] += hist_w[v];
        }

        /* 3) Estadisticos finales */
        double media = tot_sum / tot_n;
        double varianza = tot_sq / tot_n - media * media;
        if (varianza < 0) varianza = 0;
        double desv = sqrt(varianza);
        double cv = (media != 0.0) ? (desv / media) * 100.0 : 0.0;
        double armonica = (tot_inv > 0) ? tot_pos / tot_inv : 0.0;
        double geometrica = (tot_pos > 0) ? exp(tot_log / tot_pos) : 0.0;

        long long k1 = (long long)(tot_n - 1) / 2;
        long long k2 = (long long)tot_n / 2;
        double mediana = (valor_en(hist_tot, k1) + valor_en(hist_tot, k2)) / 2.0;

        unsigned int maxf = 0;
        for (int v = 0; v < NH; v++) if (hist_tot[v] > maxf) maxf = hist_tot[v];
        int modas[MAXMODAS], nmodas = 0, total_modas = 0;
        for (int v = 0; v < NH; v++) {
            if (hist_tot[v] == maxf) {
                if (nmodas < MAXMODAS) modas[nmodas++] = v;
                total_modas++;
            }
        }

        double t1 = MPI_Wtime();
        /* ---- fin del tiempo medido ---- */

        printf("  ESTADISTICAS DESCRIPTIVAS - MPI (por red)\n");
        printf("Procesos totales : %d (1 maestro + %d trabajadores)\n", size, nw);
        printf("Maestro          : %s (rank 0, solo reparte y une resultados)\n", host);
        for (int w = 1; w <= nw; w++)
            printf("Trabajador %d     : %s  (%lld datos, calculo local %.6f s)\n",
                   w, nombres[w], cnt_w[w], t_local[w]);
        printf("N (cantidad de datos) : %.0f\n", tot_n);
        printf("Media                 : %.6f\n", media);
        printf("Mediana               : %.6f\n", mediana);
        printf("Moda(s)               : ");
        for (int i = 0; i < nmodas; i++) printf("%d%s", modas[i], (i < nmodas - 1) ? ", " : "");
        if (total_modas > nmodas) printf(" ... (%d modas en total)", total_modas);
        printf("  [frecuencia %u]\n", maxf);
        printf("Desviacion estandar   : %.6f\n", desv);
        printf("Varianza              : %.6f\n", varianza);
        printf("Valor maximo          : %.0f\n", gmax);
        printf("Valor minimo          : %.0f\n", gmin);
        printf("Coef. de variacion    : %.6f %%\n", cv);
        printf("Media armonica        : %.6f\n", armonica);
        printf("Media geometrica      : %.6f\n", geometrica);
        printf("TIEMPO DE EJECUCION (solo procesamiento, incluye red): %.6f segundos\n", t1 - t0);

        fflush(stdout);

        free(datos); free(st_w); free(hist_tot); free(hist_w);
    } else {
        /*  TRABAJADOR  */
        int cnt;
        MPI_Recv(&cnt, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        int *mi = (int *)malloc((size_t)cnt * sizeof(int));
        MPI_Recv(mi, cnt, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        unsigned int *hist = (unsigned int *)malloc(NH * sizeof(unsigned int));
        double st[NST];

        double a = MPI_Wtime();
        procesar(mi, cnt, st, hist);
        st[8] = MPI_Wtime() - a;

        char nombre[MPI_MAX_PROCESSOR_NAME] = {0};
        strncpy(nombre, host, MPI_MAX_PROCESSOR_NAME - 1);

        MPI_Send(st, NST, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
        MPI_Send(hist, NH, MPI_UNSIGNED, 0, 3, MPI_COMM_WORLD);
        MPI_Send(nombre, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, 4, MPI_COMM_WORLD);

        free(mi); free(hist);
    }

    MPI_Finalize();
    return 0;
}
