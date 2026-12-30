# IID integral v3: correção numérica do Ghostbuster

> Histórico: a tentativa v3 atingiu 24h na busca de características. Use o
> [roteiro v4](IID_INTEGRAL_ABAPORU_V4.md), com busca paralela e checkpoints.

## Diagnóstico da tentativa v2

O job `45592_0` falhou com `overflow encountered in cast` ao gravar uma
característica simbólica em `feature_matrix`. Durou 12m07s, com MaxRSS
5.441.308 KiB (aproximadamente 5,19 GiB), dentro dos 128 GiB pedidos. O traceback
localiza a falha na construção das matrizes dos folds internos, antes do ajuste
final e da avaliação externa. Esse job não produziu métricas IID válidas.

Os vetores, operadores e redutores usavam float64, mas a matriz os convertia para
float32. Razões entre probabilidades pequenas e suas variâncias podem superar
o limite de float32 (aproximadamente 3,4e38) e continuar finitas em float64.
Uma fixture com probabilidades da ordem de 1e-30 reproduziu a falha na mesma
atribuição. A matriz agora preserva float64 até o classificador. O uso de arrays
NumPy de ponto flutuante sem redução explícita a float32 é consistente com
[featurize.py original](https://github.com/vivek3141/ghostbuster/blob/master/utils/featurize.py)
e com a [extração simbólica original](https://github.com/vivek3141/ghostbuster/blob/master/utils/symbolic.py).

As fórmulas, 2.534 candidatos simbólicos, sete características manuais, busca
greedy, critérios de seleção, parâmetros e splits permanecem os mesmos. Nenhuma
linha ou característica é descartada, e não se aplica clipping. Infinitos e NaNs
continuam bloqueados; overflow em uma operação agora informa registro e expressão.
A precisão da matriz é registrada como `feature_dtype: float64` nos metadados.

Essa é uma correção da representação numérica, sem adaptação guiada por métricas
de teste. Valores finitos anteriormente arredondados a float32 podem mudar com
double precision; por isso resultados de implementações diferentes não são
misturados. Os ensaios de escala anteriores permanecem evidência histórica da
versão float32, não medição do custo ou desempenho da versão corrigida.

Os testes de regressão cobrem valores finitos acima do limite float32, as 2.534
expressões sobre uma fixture de probabilidades pequenas, padronização desses
valores e rejeição de overflow genuíno em variância e norma L2. Os testes do
controlador conferem criação da v3 preservando arquivos v2, cobertura das 240
tarefas e retomada. Submissão e espera Slurm são simuladas nos testes; nenhum
experimento ou processamento do corpus foi executado localmente.

## Versionamento, reaproveitamento e recursos

O hash da implementação faz parte do task ID. O plano agora é
`results/evaluation/n2-advanced-v1/plans/iid-operational-v3.csv`, com etapas
`iid-v3-*`, sumário `summary_iid_v3/` e exportação `iid_report_v3/`. O plano v2,
seus diretórios de tarefas e marcadores ficam preservados. O controlador não
tenta retomá-los como se tivessem sido executados com o código corrigido.

Os mesmos caches LM e UPOS completos são usados diretamente. Não é necessário
baixar modelos, calcular probabilidades, anotar textos ou repetir o estudo de
escala. O dataset e as configurações científicas permanecem congelados.

A matriz passa de quatro para oito bytes por elemento; isso dobra apenas o
armazenamento das matrizes de características, não necessariamente todo o RSS.
São cerca de 1,38 GiB por matriz de 73.143 × 2.541, ou 5,54 GiB para as matrizes
dos quatro folds internos, antes de outras estruturas e cópias. Mantêm-se
16 CPUs, 128 GiB e 24h, sem GPU. O tempo do ajuste integral ainda precisa ser
medido no cluster; não há garantia de conclusão nas 24h.

O primeiro Ghostbuster (semente 20261105, fold 0) continua sendo a guarda de
recursos. Se concluir, ele já conta entre os quinze ajustes. Depois vêm 225
avaliações dos demais modelos e catorze Ghostbusters isolados. Não há meta de
AUC ou acurácia para liberar as etapas restantes. O status de ajuste não
substitui as métricas e o marcador de conclusão.

## Modelos e métricas

São as mesmas 16 configurações × três sementes × cinco folds = 240 avaliações:
quatro estilométricos (`stylo_lr`, `stylo_svm` e as variantes `no_structure`),
seis ALTA adaptados (`alta_nb`, `alta_delta`, `alta_readability`, `alta_pos`,
`alta_entropy`, `alta_vote`), Ghostbuster adaptado, dois Binoculars (Falcon e
Qwen adaptado) e três Fast-DetectGPT (GPT-J/Neo, Falcon e Qwen adaptado).

As métricas continuam ROC-AUC, acurácia balanceada, TPR/recall, FPR efetivo,
precisão, F1, acurácia e matrizes de confusão. Os limiares Youden, FPR alvo 1%
e 5% são calibrados exclusivamente na validação. ICs de 95% usam 2.000
réplicas bootstrap por grupo; folds repetidos não são tratados como novos
documentos independentes. Precisão indefinida permanece explicitamente nula.
Os [detalhes metodológicos do IID](IID_INTEGRAL_ABAPORU_V2.md) permanecem válidos;
os comandos e caminhos atuais são os desta página.

## Comandos em ordem

### 1. PowerShell no computador local

O helper publica somente a correção, o controlador versionado, testes e
documentação correspondentes. Não inclui `paper/`, `FAPESP/` nem resultados.

```powershell
cd "C:\Users\Victor\Documents\ic horus\benchmark"
& .\scripts\publish_advanced_iid_v3.ps1
```

### 2. Atualizar e testar no Abaporu

O subshell interrompe o bloco em caso de erro sem fechar o terminal. Execute
o próximo bloco somente se os testes passarem. Os testes usam fixtures pequenas,
sem processamento do corpus nem submissão real ao Slurm.

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
(
  set -e
  git pull --ff-only
  source scripts/abaporu_advanced_env.sh
  "$HORUS_ADV_PYTHON" -m pytest -p no:cacheprovider -q \
    tests/test_ghostbuster_adapted.py tests/test_operating_points.py \
    tests/test_binary_detection_metrics.py tests/test_advanced_iid.py \
    tests/test_advanced_campaign.py tests/test_advanced_stage_wait.py \
    tests/test_advanced_submit.py tests/test_summarize_advanced.py
  bash -n scripts/run_advanced_abaporu.sh
  bash -n scripts/submit_advanced_abaporu.sh
)
```

### 3. Entrar no tmux

```bash
tmux new -As horus-iid-integral
```

### 4. Dentro do tmux: iniciar a execução corrigida

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
export HORUS_ADV_PARTITION=h200
export HORUS_COMPLETION_GRACE_SECONDS=120
export HORUS_CPU_CONCURRENT=4
export HORUS_GHOST_CONCURRENT=1
bash scripts/run_advanced_abaporu.sh iid-integral
printf 'Código de saída: %s\n' "$?"
```

A primeira etapa exibida deve ser `Starting stage: iid-v3-plan`. Use somente
uma instância desse controlador. Ele mede o primeiro ajuste, verifica sua
conclusão e segue automaticamente; repetir o mesmo comando retoma tarefas
completas da v3. Uma interrupção dentro da busca Ghostbuster exige reiniciar
aquele ajuste. Para sair do tmux sem parar, Ctrl+B, solte e pressione D.

### 5. Conferir em outro terminal

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
bash scripts/run_advanced_abaporu.sh iid-status
sacct -u "$USER" --starttime "$(date -d '7 days ago' +%F)" -X \
  --format=JobID%24,JobName%22,State%22,ExitCode,Elapsed
```

A exportação é automática ao fim e fica em
`results/evaluation/n2-advanced-v1/iid_report_v3/`. Para repetir somente a
exportação já concluída, use `bash scripts/run_advanced_abaporu.sh iid-export`.
