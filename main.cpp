#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <omp.h>

/**
 * Projeto: Multiplicação de Matrizes Paralela com OpenMP
 * Disciplina: Arquiteturas Paralelas e Distribuídas
 */

#define N 1000 // Tamanho das matrizes (N x N)

void fill_matrix(std::vector<std::vector<double>>& matrix) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            matrix[i][j] = (double)rand() / RAND_MAX;
        }
    }
}

int main() {
    // Semente para números aleatórios
    srand(time(NULL));

    // Alocação das matrizes A, B e Resultado C
    std::vector<std::vector<double>> A(N, std::vector<double>(N));
    std::vector<std::vector<double>> B(N, std::vector<double>(N));
    std::vector<std::vector<double>> C(N, std::vector<double>(N, 0.0));

    std::cout << "Inicializando matrizes " << N << "x" << N << "..." << std::endl;
    fill_matrix(A);
    fill_matrix(B);

    double start_time = omp_get_wtime();

    /* 
     * MODELO FORK-JOIN:
     * A diretiva '#pragma omp parallel for' inicia o modelo fork-join.
     * O 'fork' ocorre aqui: a thread mestre cria um time de threads para executar o loop.
     */
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            /* 
             * PARALELISMO:
             * O trabalho de cálculo de cada célula C[i][j] é distribuído entre as threads.
             * O uso de 'collapse(2)' permite que o OpenMP paralelize tanto o loop i quanto o j,
             * aumentando a granularidade do paralelismo.
             */
            double sum = 0.0;
            for (int k = 0; k < N; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
    /*
     * O 'join' ocorre implicitamente ao final do loop paralelo, onde as threads se sincronizam
     * e apenas a thread mestre continua a execução.
     */

    double end_time = omp_get_wtime();

    std::cout << "Multiplicacao concluida com sucesso." << std::endl;
    std::cout << "Tempo de execucao: " << (end_time - start_time) << " segundos." << std::endl;

    // Validação simples (exibe apenas o primeiro elemento para confirmar cálculo)
    std::cout << "Validacao (C[0][0]): " << C[0][0] << std::endl;

    return 0;
}
