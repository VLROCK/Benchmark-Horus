# IID integral: métricas operacionais e Ghostbuster isolado

> Histórico v2: após o overflow de armazenamento float32 no job 45592_0,
> a execução atual passou à [v3](IID_INTEGRAL_ABAPORU_V3.md). Use os comandos
> dessa página. As definições científicas abaixo permanecem como referência.

## Escopo aprovado

O release continua `horus-n2-iid-v1`, com 107.566 documentos, os mesmos splits,
sementes 20261105/20261106/20261107 e cinco folds IID. São **16 configurações ×
3 sementes × 5 folds = 240 avaliações**. Os caches LM e UPOS são reaproveitados;
esta fase não repete inferência GPU ou anotação linguística.

A configuração operacional está em `configs/experiments/advanced_iid_execution_v2.yaml`.
Ela não modifica `advanced_detectors_n2_v1.yaml`, os parâmetros dos detectores ou
a identidade dos caches. O novo plano é `plans/iid-operational-v2.csv`, sob
`results/evaluation/n2-advanced-v1/`. Planos antigos são preservados. O código do
avaliador e das novas métricas entra no hash dos novos task IDs.

## Modelos

| Família | Configurações |
|---|---|
| Estilometria | `stylo_lr`, `stylo_svm`, `stylo_lr_no_structure`, `stylo_svm_no_structure` |
| ALTA 2024 adaptado | `alta_nb`, `alta_delta`, `alta_readability`, `alta_pos`, `alta_entropy`, `alta_vote` |
| Ghostbuster PT-BR | `ghostbuster_ptbr_adapted` |
| Binoculars | `binoculars_falcon`, `binoculars_qwen_adapted` |
| Fast-DetectGPT | `fastdetect_gptj_neo`, `fastdetect_falcon`, `fastdetect_qwen_adapted` |

Mantêm-se os pares congelados e o teto nativo de 512 tokens. Fonte, gerador e
theme não são features dos classificadores. As adaptações continuam identificadas.
BERTimbau, `word_lr`, `char4_lr`, `char4_svm`, sondas superficiais e `human_iforest`
anteriores serão comparadores de referência; este comando não os retreina.
Comparações posteriores devem alinhar os mesmos IDs válidos.

## Métricas e incerteza

O esquema anterior de `evaluation.metrics` fica intacto: ROC-AUC, acurácia
balanceada e TPR/FPR nos limiares operacionais. A nova seção `operating_points`
acrescenta precisão, recall, F1, acurácia, acurácia balanceada, FPR, suporte por
classe e matrizes TN/FP/FN/TP.

São três limiares, todos calibrados na validação: **Youden**, **FPR alvo 1%** e
**FPR alvo 5%**. A regra permanece `score >= threshold`, com `synthetic` positivo.
Recall é o TPR no mesmo ponto. O FPR efetivo é medido no teste, mesmo que exceda
o alvo da validação. Não há ajuste de limiar ou escolha de configuração pelo teste.

Os ICs de 95% usam 2.000 réplicas bootstrap estratificadas por classe, sorteando
grupos `probe_group_id` completos. Na consolidação, os folds compartilham a mesma
população e os mesmos sorteios por réplica; não se contam cinco previsões de um
texto como cinco documentos independentes. São médias de métricas por fold,
acompanhadas de matrizes individuais e médias das contagens. As sementes são
apresentadas separadamente: não são três corpora independentes.

Precisão sem previsão positiva fica `null` no JSON e vazia no CSV, com
`precision_defined=false`. Recall e F1 permanecem definidos quando há sintéticos
no suporte. Se qualquer fold tiver precisão indefinida, sua média também fica
indefinida. Se qualquer réplica bootstrap for indefinida, não se publica um IC
condicionado somente às réplicas restantes: a tabela mostra quantas foram definidas.

As métricas originais permanecem em `metrics.csv`. As novas estão em
`operating_points.csv`, por modelo, semente e ponto operacional, com ICs, flags e
matrizes. Os resultados antigos continuam legíveis e não precisam ser refeitos.

## Jobs e recursos

1. O preflight confere a verificação já existente e os manifests dos caches.
2. Executa primeiro o Ghostbuster integral da semente 20261105/fold 0. Esse
   resultado é um dos quinze ajustes finais e será preservado.
3. Executa as 225 avaliações dos demais modelos em 57 lotes de até quatro.
4. Executa os outros catorze Ghostbusters, **um ajuste por tarefa Slurm**, com
   concorrência padrão um. Nenhum deles divide a alocação com outro ajuste.
5. Verifica as 240 tarefas, consolida 48 grupos modelo×semente e exporta o pacote.

O primeiro ajuste é uma guarda de recursos, sem meta de acurácia e sem adaptação
automática do método. Se falhar, o fluxo para. Uma retomada reutiliza ajustes com
artefatos válidos. A separação de um Ghostbuster por alocação também vale para
planos OOD/common novos gerados pelo controlador genérico.

O pedido CPU permanece 16 CPUs, 128 GiB e até 24 horas por alocação; **nenhuma GPU
é solicitada**. A partição `h200` também oferece CPUs. Ainda não há garantia de
que todo ajuste integral caiba nas 24 horas. O Ghostbuster grava `progress.json`
e `progress.jsonl` por tarefa, com estágio, tempo de CPU e RSS.

O tempo de ajuste exclui carregamento anterior do cache, bootstrap e fila; o
RSS cobre o processo inteiro. O progresso de ajuste `complete` não substitui o
`metrics.json` e o marcador final: o cálculo dos ICs ocorre depois do ajuste.
Uma interrupção dentro do ajuste exige recomeçar esse ajuste; o progresso não é
checkpoint da busca. Caches e tarefas já concluídas são preservados. A espera
para visibilidade de marcadores continua 120 segundos, configurável.

## Comandos em ordem

### 1. Computador local, PowerShell

O helper cria commit apenas dos arquivos desta implementação e faz push. Não
inclui resultados, `paper/` ou outras alterações locais. `-NoPush` deixa só o commit.

```powershell
cd "C:\Users\Victor\Documents\ic horus\benchmark"
& .\scripts\publish_advanced_iid_v2.ps1
```

### 2. Abaporu: atualizar e testar

O subshell para em caso de falha sem fechar seu terminal. Os testes usam fixtures
pequenos, sem processamento do corpus ou submissão real de jobs.

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
(
  set -e
  git pull --ff-only
  source scripts/abaporu_advanced_env.sh
  "$HORUS_ADV_PYTHON" -m pytest -p no:cacheprovider -q \
    tests/test_operating_points.py tests/test_binary_detection_metrics.py \
    tests/test_advanced_iid.py tests/test_advanced_campaign.py \
    tests/test_advanced_stage_wait.py tests/test_advanced_submit.py \
    tests/test_summarize_advanced.py
)
```

Não repita `install`, `download`, `prepare`, `pilot`, `cache` ou `ghost-scale`.
Usam-se o ambiente já instalado e os arquivos congelados existentes.

### 3. Entrar em uma sessão persistente

```bash
tmux new -As horus-iid-integral
```

### 4. Dentro do tmux, iniciar o IID integral

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
export HORUS_ADV_PARTITION=h200
export HORUS_COMPLETION_GRACE_SECONDS=120
export HORUS_CPU_CONCURRENT=4
export HORUS_GHOST_CONCURRENT=1
bash scripts/run_advanced_abaporu.sh iid-integral
```

O comando inclui o primeiro Ghostbuster, a continuação e os relatórios. Para
medir apenas o primeiro ajuste, use `iid-first`; depois `iid-integral` reutiliza
esse resultado. Mantenha uma única instância do controlador da fase. Para sair
sem parar, pressione Ctrl+B, solte e pressione D.

### 5. Conferir em outro terminal ou janela tmux

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
bash scripts/run_advanced_abaporu.sh iid-status
sacct -u "$USER" --starttime "$(date -d '7 days ago' +%F)" -X \
  --format=JobID%24,JobName%22,State%22,ExitCode,Elapsed
```

O status mostra cada modelo, faltantes, casos sem suporte e o progresso inicial.
A fila vazia não substitui a checagem dos artefatos.

Se uma versão antiga voltar imediatamente ao prompt sem submeter jobs, confira
a versão de `submit_advanced_abaporu.sh`: o validador precisa aceitar dígitos em
nomes como `iid-v2-plan`. A versão corrigida aceita letras minúsculas, dígitos e
hífens, com letra inicial, e imprime erros de validação. Falha ao consultar
pendências em Python também é propagada, em vez de parecer um plano vazio.
O início normal mostra `Starting stage: iid-v2-plan` e, ao submeter, o ID Slurm.
Atualize o código antes de repetir a fase; não é necessário refazer caches.

### 6. Exportar novamente, se necessário após conclusão

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
bash scripts/run_advanced_abaporu.sh iid-export
```

O script integral já exporta para `results/evaluation/n2-advanced-v1/iid_report_v2/`.
O pacote inclui métricas, precisão/recall/F1, matrizes, subgrupos, cobertura,
figuras, plano, configurações, lock e recursos da primeira execução. Não inclui
textos, Parquets, checkpoints ou probabilidades por token.

As saídas completas ficam em `runs/`, `summary_iid_v2_shards/` e `summary_iid_v2/`,
sob a raiz atual. OOD, prefixo comum e ataques seguem em suas fases próprias,
após a leitura dos resultados IID; não são executados por este comando.

## Referências

Os parâmetros e adaptações permanecem em [ADVANCED_ABAPORU.md](ADVANCED_ABAPORU.md).
A anotação POS serve aos modelos estilométricos e à adaptação do
[ALTA 2024](https://aclanthology.org/2024.alta-1.19/). Ghostbuster, Binoculars e
Fast-DetectGPT reutilizam seus escores próprios. Nenhuma meta mínima de AUC ou
F1 foi introduzida para decidir se o benchmark é válido.
