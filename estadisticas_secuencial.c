/*
 * 
 *  TRABAJO FINAL - PROGRAMACION PARALELA
 *  Problema 2: Estadisticas descriptivas de un arreglo
 *  Version: SECUENCIAL (un solo hilo)  -> sirve como referencia para
 *           las versiones OpenMP, MPI y CUDA.
 *
 *  Reglas matematicas acordadas por el equipo:
 *    - N = 10,000,500 datos enteros en el rango [0, 1,000,000]
 *    - Media armonica y geometrica: se excluyen los ceros (solo positivos)
 *    - Varianza POBLACIONAL (se divide entre N)
 *    - Desviacion estandar = sqrt(varianza)
 *    - Coeficiente de variacion = (desv. estandar / media) * 100
 *    - Mediana y moda mediante histograma de 1,000,001 posiciones
 *    - Mediana con N par = promedio de los dos valores centrales
 *      (posiciones N/2 y N/2 + 1, contando desde 1)
 *
 *  Uso:  estadisticas_secuencial.exe [ruta_del_archivo]
 *        (si no se indica ruta, se usa "datos_10M.txt")
 * 
 */

#define _CRT_SECURE_NO_WARNINGS   /* evita avisos de fopen/fscanf en Visual Studio */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

/*  Constantes del equipo  */
#define N_ESPERADO   10000500LL   /* cantidad exacta de datos               */
#define VALOR_MIN    0            /* limite inferior del rango (incluido)   */
#define VALOR_MAX    1000000      /* limite superior del rango (incluido)   */
#define TAM_HIST     (VALOR_MAX - VALOR_MIN + 1)   /* 1,000,001 posiciones  */

/*  Resultados  */
typedef struct {
    double media;
    double mediana;
    int    valor_min;
    int    valor_max;
    double varianza;
    double desv_est;
    double coef_var;          /* en porcentaje */
    double media_armonica;
    double media_geometrica;
    long long n_pos;          /* cantidad de valores positivos (> 0) */
    unsigned int frec_moda;   /* frecuencia maxima                   */
    int    cant_modas;        /* cuantas modas hay (empates)         */
} Resultados;

/* 
 *  FASE 1: LECTURA Y VALIDACION  (NO se incluye en el tiempo medido)
 *  Lee el archivo de texto (un numero por linea) y lo copia a un arreglo.
 *  Devuelve el arreglo (hay que liberarlo con free) o NULL si hubo error.  */
static int *leer_archivo(const char *ruta, long long *cantidad_leida)
{
    FILE *f = fopen(ruta, "r");
    if (f == NULL) {
        fprintf(stderr, "ERROR: no se pudo abrir el archivo \"%s\".\n", ruta);
        return NULL;
    }

    int *datos = (int *)malloc((size_t)N_ESPERADO * sizeof(int));  /* ~40 MB */
    if (datos == NULL) {
        fprintf(stderr, "ERROR: no hay memoria suficiente para el arreglo.\n");
        fclose(f);
        return NULL;
    }

    long long n = 0;
    long long valor;
    int r;

    while ((r = fscanf(f, "%lld", &valor)) == 1) {
        if (n >= N_ESPERADO) {
            fprintf(stderr, "ERROR: el archivo tiene MAS de %lld numeros.\n", N_ESPERADO);
            free(datos); fclose(f);
            return NULL;
        }
        if (valor < VALOR_MIN || valor > VALOR_MAX) {
            fprintf(stderr, "ERROR: dato fuera de rango en la posicion %lld: %lld "
                            "(rango permitido: %d a %d).\n",
                    n + 1, valor, VALOR_MIN, VALOR_MAX);
            free(datos); fclose(f);
            return NULL;
        }
        datos[n++] = (int)valor;
    }

    /* fscanf devuelve EOF (-1) al terminar bien; 0 si encontro algo no numerico */
    if (r == 0) {
        fprintf(stderr, "ERROR: dato invalido (no numerico) despues de %lld numeros leidos.\n", n);
        free(datos); fclose(f);
        return NULL;
    }
    fclose(f);

    if (n != N_ESPERADO) {
        fprintf(stderr, "ERROR: cantidad incorrecta de numeros. Se esperaban %lld y se leyeron %lld.\n",
                N_ESPERADO, n);
        free(datos);
        return NULL;
    }

    *cantidad_leida = n;
    return datos;
}

/* 
 *  FASE 2: PROCESAMIENTO  (ESTA es la parte que se mide con clock())
 *  Incluye: histograma, suma, minimo, maximo, media, varianza, desviacion,
 *  coeficiente de variacion, mediana, modas, media armonica y geometrica.
 *  NO incluye: lectura del archivo ni impresion de resultados.
 *
 *  Idea clave: como los datos son enteros entre 0 y 1,000,000, en vez de
 *  ordenar 10 millones de numeros usamos un HISTOGRAMA: hist[v] = cuantas
 *  veces aparece el valor v. Con eso salen mediana, moda, min y max.
 *  */
static int procesar(const int *datos, long long n,
                    unsigned int *hist, int *modas, Resultados *res)
{
    long long i;
    int v;

    /* --- 1) Recorrido unico del arreglo: histograma y suma exacta --------- */
    unsigned long long suma = 0ULL;          /* entero de 64 bits: suma EXACTA */
    for (i = 0; i < n; i++) {
        hist[datos[i]]++;
        suma += (unsigned long long)datos[i];
    }

    /* --- 2) Media aritmetica ---------------------------------------------- */
    res->media = (double)suma / (double)n;

    /* --- 3) Recorrido del histograma (1,000,001 posiciones) -------------- */
    long long acumulado = 0;
    long long pos_inf = n / 2;       /* posicion del dato central inferior (1-based) */
    long long pos_sup = n / 2 + 1;   /* posicion del dato central superior (1-based) */
    int med_inf = -1, med_sup = -1;

    unsigned int max_frec = 0;
    int minimo = -1, maximo = -1;

    double suma_cuad_dif = 0.0;      /* sum( (x - media)^2 )  -> varianza  */
    double suma_inversos = 0.0;      /* sum( 1/x ) con x > 0  -> armonica  */
    double suma_logs     = 0.0;      /* sum( ln(x) ) con x > 0 -> geometrica */
    long long n_pos = 0;

    for (v = VALOR_MIN; v <= VALOR_MAX; v++) {
        unsigned int f = hist[v];
        if (f == 0) continue;

        /* minimo y maximo */
        if (minimo < 0) minimo = v;
        maximo = v;

        /* mediana: buscamos en que valor se alcanzan las posiciones centrales */
        long long previo = acumulado;
        acumulado += f;
        if (med_inf < 0 && previo < pos_inf && acumulado >= pos_inf) med_inf = v;
        if (med_sup < 0 && previo < pos_sup && acumulado >= pos_sup) med_sup = v;

        /* moda: frecuencia maxima */
        if (f > max_frec) max_frec = f;

        /* varianza (dos pasadas: primero la media, luego las diferencias) */
        double dif = (double)v - res->media;
        suma_cuad_dif += (double)f * dif * dif;

        /* medias armonica y geometrica: solo valores positivos */
        if (v > 0) {
            suma_inversos += (double)f / (double)v;
            suma_logs     += (double)f * log((double)v);
            n_pos         += f;
        }
    }

    /* Mediana: si N es par se promedian los dos centrales; si es impar, es uno */
    if (n % 2 == 0) res->mediana = ((double)med_inf + (double)med_sup) / 2.0;
    else            res->mediana = (double)med_sup;

    res->valor_min = minimo;
    res->valor_max = maximo;

    /* Varianza poblacional (entre N), desviacion y coeficiente de variacion */
    res->varianza = suma_cuad_dif / (double)n;
    res->desv_est = sqrt(res->varianza);
    res->coef_var = (res->media != 0.0) ? (res->desv_est / res->media) * 100.0 : 0.0;

    /* Media armonica y geometrica (solo positivos) */
    res->n_pos = n_pos;
    if (n_pos > 0) {
        res->media_armonica   = (double)n_pos / suma_inversos;
        res->media_geometrica = exp(suma_logs / (double)n_pos);
    } else {
        res->media_armonica = 0.0;
        res->media_geometrica = 0.0;
    }

    /*  4) Todas las modas (si hay empate se guardan todas)  */
    res->frec_moda = max_frec;
    res->cant_modas = 0;
    for (v = VALOR_MIN; v <= VALOR_MAX; v++) {
        if (hist[v] == max_frec) modas[res->cant_modas++] = v;
    }
    return 0;
}

/* PROGRAMA PRINCIPAL */
int main(int argc, char *argv[])
{
    const char *ruta = (argc > 1) ? argv[1] : "datos_10M.txt";
    long long n = 0;

    printf(" Estadisticas descriptivas - Version SECUENCIAL \n");
    printf("Archivo de entrada: %s\n", ruta);

    /*  FASE 1: lectura (fuera del tiempo medido)  */
    printf("Leyendo y validando datos...\n");
    int *datos = leer_archivo(ruta, &n);
    if (datos == NULL) return 1;
    printf("Lectura correcta: %lld datos validos.\n\n", n);

    /* Memoria para el histograma (4 MB) y para la lista de modas */
    unsigned int *hist = (unsigned int *)calloc((size_t)TAM_HIST, sizeof(unsigned int));
    int *modas = (int *)malloc((size_t)TAM_HIST * sizeof(int));
    if (hist == NULL || modas == NULL) {
        fprintf(stderr, "ERROR: no hay memoria suficiente para el histograma.\n");
        free(datos); free(hist); free(modas);
        return 1;
    }

    Resultados res;

    /*  FASE 2: procesamiento (SI se mide)  */
    clock_t inicio = clock();
    procesar(datos, n, hist, modas, &res);
    clock_t fin = clock();
    double tiempo_s = (double)(fin - inicio) / (double)CLOCKS_PER_SEC;

    /*  FASE 3: impresion de resultados (fuera del tiempo medido)  */
    printf(" RESULTADOS \n");
    printf(" 1) Media aritmetica     : %.6f\n", res.media);
    printf(" 2) Mediana              : %.6f\n", res.mediana);
    printf(" 3) Moda(s)              : frecuencia %u, %d moda(s):",
           res.frec_moda, res.cant_modas);
    {
        int k;
        for (k = 0; k < res.cant_modas; k++) printf(" %d", modas[k]);
        printf("\n");
    }
    printf(" 4) Desviacion estandar  : %.6f\n", res.desv_est);
    printf(" 5) Varianza             : %.6f\n", res.varianza);
    printf(" 6) Valor maximo         : %d\n", res.valor_max);
    printf(" 7) Valor minimo         : %d\n", res.valor_min);
    printf(" 8) Coef. de variacion   : %.6f %%\n", res.coef_var);
    printf(" 9) Media armonica       : %.6f   (N_pos = %lld)\n", res.media_armonica, res.n_pos);
    printf("10) Media geometrica     : %.6f   (N_pos = %lld)\n", res.media_geometrica, res.n_pos);
    printf("Tiempo de procesamiento (sin lectura ni impresion): %.6f segundos\n", tiempo_s);

    free(datos);
    free(hist);
    free(modas);
    return 0;
}
