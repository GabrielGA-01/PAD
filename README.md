# Execução do código
Entre em /src usando 'cd src'
Execute o arquivo './executar.sh' para criar limpar as pastas de resultados, compilar e executar os códigos
A pasta objects em os arquivos executáveis gerados de cada um dos códigos
A pasta csv_time contém os tempos de execução para cada tamanho de bloco em cada um dos códigos
A pasta perfs contém informações sobre a cache, número de ciclos e instruções referentes às execuções de cada um dos códigos em cada umd dos cenários

# Execução com MPI + OpenMP
O benchmark híbrido usa o arquivo `src/6_conv_mpi_omp.cpp` e deve ser executado em Linux. É necessário ter `g++` com suporte a OpenMP, OpenMPI (`mpic++` e `mpirun`) e uma CPU com suporte a AVX2. No Ubuntu/WSL, instale o compilador e o MPI com:

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev
```

Execute o script a partir da pasta `src`:

```bash
cd src
./executar_mpi_omp.sh
```

O script compila o programa e testa os tamanhos de imagem `8192` e `16384`, os modos `0` (troca de halo bloqueante) e `1` (sobreposição da comunicação com o cálculo), cinco repetições e 50 iterações por execução. As combinações de processos MPI (`P`) e threads OpenMP (`T`) são geradas automaticamente com base nos recursos de CPU detectados, limitando `P × T` ao número de CPUs lógicas. A bateria pode levar algum tempo.

Os resultados são gravados em `src/csv_time/6_conv_mpi_omp.csv`; os horários de cada execução ficam em `src/csv_time/timestamps_mpi_omp.csv`. Para integrar a medição de potência do HWiNFO64, salve o log como `src/hwinfo_log.csv` e execute:

```bash
python3 integrar_hwinfo.py
```

Para gerar o resumo e os gráficos a partir do CSV:

```bash
python3 analisar_mpi_omp.py
```

Esse analisador requer `pandas` e `matplotlib`. A execução MPI também mede energia via RAPL quando os contadores estão disponíveis; caso contrário, essa métrica aparece como `-1`.

# Coleta dos dados de energia
No caso dos exercícios 1 e 2 é preciso utilizar o programa HWiNFO (Windows) para coletar o log de consumo de energia do computado. Esse log dever ser salvo com o nome 'energia.CSV'.

Após ter o log é preciso copiar ele para o diretório 'src/.

# Interpretação dos resultados

Instale as dependências do Python utilizando 'pip intall -r requirements.txt'

Após isso, é preciso executar o código de 'script_aux.py', que irá ler o log gerado e cruzar informações com o tempo de início e de fim, para coletar informações de energia e utilizar os perfs gerados para gerar as métricas de cada um dos cenários.