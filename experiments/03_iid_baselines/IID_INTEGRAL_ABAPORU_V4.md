# IID v4: busca Ghostbuster paralela e retomável

## Diagnóstico observado

O job 45594_0, da v3 float64, avançou durante 24 horas e foi encerrado pelo
Slurm por `TIMEOUT`, sem erro numérico reportado. O último progresso estava na
etapa 30 da busca greedy, com contador de 74.700 avaliações (incluindo uma
avaliação inicial do baseline manual). Essas avaliações
incluem novas combinações de características em cada etapa, e não 74.700
características distintas. A gramática continua tendo 2.534 expressões.

O Slurm registrou 45h01m22s de CPU em 24h00m08s de parede, aproximadamente
1,88 núcleo em média dos 16 reservados (11,7% da capacidade nominal CPU).
O MaxRSS do batch foi 10.746.460 KiB, aproximadamente 10,25 GiB, com 128 GiB
solicitados. O observador do processo registrou pico de 10.859.257.856 bytes,
aproximadamente 10,11 GiB. São medições distintas. O gargalo observado é a busca
sequencial, sem indício de esgotamento de RAM nesse job.

A etapa 30 não é uma estimativa de percentual total nem permite prever o tempo
restante: o número de etapas depende das melhorias obtidas nos folds internos.
Esses logs não contêm as matrizes ou os escores de todos os candidatos. Não é
possível reconstruir um checkpoint fiel a partir deles. A primeira execução v4
recomeça o ajuste; as retomadas posteriores reutilizam os checkpoints v4.

## O que muda na execução

- Oito processos `loky` avaliam candidatos independentes de uma mesma etapa.
- Cada processo usa uma thread de BLAS/OpenMP; o processo principal também
  limita as bibliotecas numéricas a uma thread durante o ajuste.
- Matrizes float64 dos folds internos são salvas sem compressão, por coluna
  (ordem Fortran), e abertas como memory maps somente para leitura. Processos
  compartilham os arquivos, em vez de receber cópias completas das matrizes.
- Cada etapa possui um checkpoint JSON atômico, atualizado a cada 32 novos
  escores e ao concluir a etapa. Em uma interrupção abrupta, repetem-se os
  resultados ainda não persistidos e o trabalho em voo.
- As matrizes completas de cada fold interno e o baseline manual também têm
  checkpoints. Uma interrupção durante a construção de um fold exige repetir
  aquele fold, preservando os folds completos.
- O ajuste final, suas predições e seus metadados são salvos antes da avaliação
  estatística. Se o processo cair depois, a retomada pode calcular as métricas
  sem repetir a busca ou o ajuste.
- Um lock do sistema operacional impede dois escritores simultâneos no mesmo
  diretório. O lock é liberado quando o processo termina, inclusive após kill.

As escolhas continuam acontecendo na ordem original da gramática, após todos
os candidatos da etapa terminarem, usando a mesma comparação estrita
`score > best + 1e-12`. A ordem de chegada dos processos não escolhe o vencedor.
Os testes incluem empates próximos que não são equivalentes a um simples argmax.

Isso utiliza os mecanismos documentados de
[processos e memória compartilhada do Joblib](https://joblib.readthedocs.io/en/stable/user_guide/parallel.html)
e o controle de
[threads internas](https://joblib.readthedocs.io/en/stable/generated/joblib.parallel_config.html).
A política de seleção completa mantém a estrutura da
[implementação Ghostbuster original](https://github.com/vivek3141/ghostbuster/blob/master/utils/featurize.py),
com as adaptações PT-BR e de folds internos já documentadas no projeto.

## Critérios científicos preservados

Não se reduzem corpus, número de candidatos, profundidade, folds ou sementes.
Não se introduz limite de etapas, novo critério de parada, clipping ou ajuste
de hiperparâmetros. Mantêm-se desconto .9, profundidade 3, C=10, max_iter=1000,
ROC-AUC nos folds internos, n-gramas e escalas ajustados somente no treino.
Os sete atributos manuais são adicionados ao classificador final como antes.
Os rótulos externos não são usados na seleção nem na identidade do checkpoint.

Os checkpoints vinculam observações cacheadas, ordem dos registros, rótulos e
folds de treino, grupos de treino quando presentes, probabilidades, tokens,
sementes, configuração, gramática, versões de software e código. Matrizes e
modelo possuem SHA-256; os JSONs de candidatos também têm checksum. Mudanças
ou corrupção geram erro, sem reutilização silenciosa. Arquivos temporários ou
sem manifesto completo não contam como checkpoints concluídos.

Os testes locais usam apenas dados artificiais: comparam a execução serial e
a execução com dois processos à redução sequencial de referência; verificam
controle de threads, interrupção, retomada parcial, corrupção, isolamento dos
rótulos externos e recuperação do ajuste final sem recalculá-lo. Esses testes
não medem tempo no corpus. Bibliotecas e arquiteturas diferentes podem produzir
pequenas diferenças de arredondamento; versões são registradas e a identidade
do checkpoint bloqueia mudanças de versão durante uma retomada.

A suíte direcionada concluiu com 88 testes passando, incluindo testes reais
com dois processos sobre fixtures e submissão/espera Slurm simuladas. Os scripts
Bash e o helper PowerShell também passaram na verificação de sintaxe.

## Recursos, armazenamento e identidade

O pedido permanece 16 CPUs, 128 GiB e nenhuma GPU. Só as etapas `iid-v4-first`
e `iid-v4-ghost` pedem **48 horas** por padrão, por argumento do `sbatch`.
`HORUS_GHOST_TIME` permite alterar o tempo solicitado, respeitando os limites
da partição/QOS. Os demais jobs mantêm seus tempos anteriores. Oito processos
não garantem ganho de oito vezes; extração inicial, leituras e ajuste final
continuam podendo limitar o desempenho.

As matrizes dos quatro folds de um ajuste com 73.143 textos somam cerca de
5,54 GiB, além de referências n-gramas, modelo e pequenos checkpoints. Os quinze
ajustes IID podem acumular aproximadamente 83 GiB somente em matrizes. Esses
arquivos ficam em `runs/<task_id>/checkpoints/`, já ignorado pelo Git. Nenhum
checkpoint antigo é apagado automaticamente. Verifique o espaço do volume antes
da campanha completa; `df` não verifica eventual quota individual.

O número real de processos pode ser definido por `HORUS_GHOST_WORKERS`, entre
1 e a quantidade de CPUs alocadas. O padrão é oito, reduzido se a alocação for
menor. Esse controle muda a execução, não os candidatos ou parâmetros do modelo.
Os metadados registram processos, intervalo, escores reaproveitados e CPU dos
novos candidatos nos workers. O observador anterior mede CPU/RSS do **processo
principal**; não confundir esse valor com memória e CPU agregadas dos filhos.
A contabilização de CPU dos candidatos exclui serialização e outros custos dos
workers. Numa retomada, os tempos medidos são os da tentativa atual, não o custo
total histórico do ajuste; o reaproveitamento fica identificado nos metadados.

A mudança de implementação gera novos task IDs e um plano v4. Permanecem os
planos, logs e artefatos v2/v3. O release, as configurações científicas e os
caches LM/UPOS são reaproveitados. São as mesmas 240 avaliações IID, com um
primeiro Ghostbuster, 225 avaliações dos demais modelos e catorze Ghostbusters
isolados. As métricas e os limiares de validação seguem o
[protocolo IID documentado](IID_INTEGRAL_ABAPORU_V2.md).

## Comandos em ordem

### 1. PowerShell local: publicar

```powershell
cd "C:\Users\Victor\Documents\ic horus\benchmark"
& .\scripts\publish_advanced_iid_v4.ps1
```

O helper publica somente implementação, configurações operacionais, testes e
documentação. Não inclui resultados, `paper/` ou `FAPESP/`.

### 2. Abaporu: atualizar e testar

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
(
  set -e
  git pull --ff-only
  source scripts/abaporu_advanced_env.sh
  "$HORUS_ADV_PYTHON" -m pytest -p no:cacheprovider -q \
    tests/test_ghostbuster_execution.py tests/test_ghostbuster_adapted.py \
    tests/test_advanced_iid.py tests/test_advanced_campaign.py \
    tests/test_advanced_submit.py tests/test_advanced_stage_wait.py \
    tests/test_operating_points.py tests/test_binary_detection_metrics.py \
    tests/test_summarize_advanced.py
  bash -n scripts/run_advanced_abaporu.sh
  bash -n scripts/submit_advanced_abaporu.sh
)
df -h .
```

Os testes incluem dois processos sobre matrizes minúsculas, sem executar o
corpus ou chamar Slurm real. Não repita download, cache ou anotação linguística.
O ambiente existente já inclui Joblib e threadpoolctl, dependência do sklearn.
Execute o próximo bloco após os testes passarem e conferir o espaço disponível.

### 3. tmux e execução integral

```bash
tmux new -As horus-iid-integral
```

Dentro do tmux, mantenha apenas um controlador da campanha:

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
export HORUS_ADV_PARTITION=h200
export HORUS_COMPLETION_GRACE_SECONDS=120
export HORUS_CPU_CONCURRENT=4
export HORUS_GHOST_CONCURRENT=1
export HORUS_GHOST_WORKERS=8
export HORUS_GHOST_TIME=48:00:00
bash scripts/run_advanced_abaporu.sh iid-integral
printf 'Código de saída: %s\n' "$?"
```

O primeiro estágio deve mostrar `iid-v4-plan`. Se uma tarefa for interrompida,
repita o mesmo bloco: a identidade e o conteúdo dos checkpoints serão
verificados antes da reutilização. Não é necessário requeue manual. A conclusão
do primeiro Ghostbuster libera automaticamente os demais modelos e as etapas de
consolidação, sem seleção de modelos ou limiares por desempenho no teste.

### 4. Acompanhar em outro terminal

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
bash scripts/run_advanced_abaporu.sh iid-status
squeue -u "$USER" -o '%.22i %.20j %.10T %.12M %.12l %R'
sacct -u "$USER" --starttime today -X \
  --format=JobID%24,JobName%22,State%22,ExitCode,Elapsed,TotalCPU
```

O resultado consolidado e exportado ficará em
`results/evaluation/n2-advanced-v1/iid_report_v4/`, incluindo a configuração
operacional Ghostbuster e os recursos da primeira execução. Matrizes, modelos
e checkpoints de busca não entram no pacote para Git.
