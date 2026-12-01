
#include <mpi.h>
#include <stdio.h>
#include <windows.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    char nombre[MPI_MAX_PROCESSOR_NAME];
    int longitud;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(nombre, &longitud);

    printf("Hola desde Rank %d de %d procesos.\n", rank, size);
    printf("Computadora: %s\n\n", nombre);

    MPI_Finalize();
    return 0;
}
