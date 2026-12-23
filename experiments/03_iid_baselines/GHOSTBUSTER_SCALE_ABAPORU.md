# Caches completos e teste de escala do Ghostbuster no Abaporu

## Objetivo e sequência

Estender a campanha aprovada a partir do piloto concluído de 240 documentos. A ordem é **caches completos → medição com 1.200 → medição com 4.800 → consolidação de recursos**. Os níveis usam as mesmas probabilidades do cache completo: não há inferência extra de GPU para medir escala CPU. A avaliação científica IID/OOD segue depois da leitura destes relatórios.

O release N2, seus splits, modelos e configurações de detecção permanecem os aprovados. Esta etapa não usa a acurácia de teste para decidir recursos, nem escolhe exemplos por escores dos detectores. O código deve ser executado pelo pesquisador no cluster. Testes locais usam apenas fixtures fabricados.

## Reaproveitamento e caches

`evaluation.native_cache` valida os caches do piloto e reaproveita registros somente quando **ID, hash do texto, configuração, lock dos modelos e implementação do scorer** são compatíveis. Os módulos originais `lm_cache.py`, `lm_probability.py` e `linguistic_cache.py` não foram alterados nesta extensão, preservando as identidades dos resultados já calculados.

- LM: os 240 registros por par são colocados nos journals nativos incompletos; o scorer calcula apenas os IDs restantes. São até 960 avaliações par×texto reaproveitadas. Shards completos são verificados e preservados. Registros de retomadas anteriores também são aproveitados.
- POS: as 240 anotações do piloto são reutilizadas por ID/hash e lock Stanza; apenas os textos novos recebem anotação. Shards nativos completos já existentes são preservados.
- O total é o release selecionado de **107.566 documentos**, não o corpus bruto de 195.154. Os relatórios registram validade/falhas sem ocultar linhas inválidas.
- Os 53 shards por população/par e os limites de recursos da campanha são mantidos. Reaproveitar 240 textos não elimina todas as alocações: os registros se distribuem entre os shards nativos.
- Uma verificação final confere população, identidade, hashes dos shards e escores consolidados, além da consolidação POS. `cache_verification.json` distingue completude de extração de validade de cada linha. Linhas inválidas devem ser examinadas antes de interpretar modelos que as utilizem.

Os resultados auxiliares são `pilot_reuse.json` e `cache_verification.json`, sob `results/evaluation/n2-advanced-v1/`. Não se deve executar seeding enquanto outra instância da extração estiver escrevendo os mesmos journals. Use uma única instância da fase; ao reconectar, a mesma fase aproveita os registros de jobs ativos/concluídos.

## Desenho da medição Ghostbuster

Configuração: `configs/experiments/ghostbuster_scale_n2_v1.yaml`.

- Semente de split: **20261105**, sem acesso aos IDs do teste congelado.
- Semente de seleção: **20261125**. As duas amostras são aninhadas e incluem os 240 documentos do piloto original.
- **1.200 documentos:** 100 por combinação classe×área. **4.800:** 400 por combinação. O complemento ao piloto distribui escolhas pelas posições de comprimento no desenvolvimento; não usa desempenho.
- Os folds originais são herdados. Treino: folds 1–4; fold 0: grupos atribuídos de modo determinístico a validação/pontuação de recursos por hash de `probe_group_id`. Cada grupo selecionado mantém o mesmo papel nos dois níveis. A inclusão de uma linha não força a inclusão de todos os membros do grupo; membros incluídos não cruzam os papéis.
- Quantidades exatas de treino/validação/pontuação ficam no manifesto. O treino será aproximadamente 80% de cada nível, não 1.200/4.800 textos inteiros.
- O piloto CPU original de 240 é preservado como referência já medida, sem novo ajuste. Seu particionamento de validação/pontuação usava alternância de grupos ordenados; os níveis novos usam hash de grupo para estabilizar papéis com o crescimento. Essa diferença é declarada e não constitui um experimento de acurácia entre amostras.
- A etapa recusa IDs fora do desenvolvimento, conteúdo alterado, grupos inconsistentes e features inválidas nos exemplos selecionados. Não troca exemplos inválidos com base em resultados do modelo.

Gramática, referências de n-gramas internos, profundidade, hiperparâmetros, CV interna e busca progressiva do Ghostbuster permanecem os mesmos. Foi acrescentado um **callback opcional de observação** ao ajuste. Um teste compara escores e metadados com/sem observador. Nenhum teto de atributos ou passos de busca foi introduzido.

O teste mede o custo do algoritmo aprovado; não é uma alternativa de treinamento com menos dados para produzir o benchmark. O conjunto de desenvolvimento usado na medição não substitui os conjuntos de treino/validação dos experimentos completos.

## Instrumentação e retomada

Cada nível registra:

- wall time, tempo CPU do processo e pico de RSS do processo;
- tempo de construção dos atributos internos, busca simbólica, referência/ajuste final e pontuação;
- número de candidatos, avaliações de candidatos, passos e atributos selecionados;
- quantidade de humanos usada na referência, hash de IDs de treino, parâmetros e versões;
- eventos e um heartbeat a cada 30 segundos em `progress.json`/`progress.jsonl`.

O pico de RSS inclui a história do processo, inclusive a leitura do cache antes do ajuste. Não é uma medição de memória exclusiva do classificador. Os tempos por etapa não precisam somar o total, pois validações e operações entre eventos também têm custo. Não são registradas métricas externas de acurácia/AUC/FPR para escolher o orçamento.

Os níveis rodam **em sequência**, cada um em uma alocação CPU com **16 CPUs, 128 GiB solicitados e limite de 24 horas**, na partição `h200`, sem solicitar GPU para o ajuste. O maior nível só é submetido após concluir o menor. O limite Slurm é um limite da execução; se houver timeout, o nível permanece incompleto e não se trata isso como parada antecipada válida do método.

Ao retomar, níveis completos são aproveitados; um ajuste interrompido precisa recomeçar naquele nível porque não há checkpoint de uma regressão/busca em andamento. Os caches LM/POS e os níveis já finalizados não precisam ser refeitos. Uma nota de progresso `running` não é prova de job ainda ativo; após SIGKILL/timeout, confira `sacct`.

Instrumentar Ghostbuster altera o hash do código do detector, usado nos futuros planos completos. Atualize o código antes de criar planos IID/OOD. Planos anteriores com código diferente não são sobrescritos automaticamente; os caches LM/POS e o piloto continuam compatíveis.

## Comandos em ordem

No computador local, publique o código novo, os testes e esta documentação. Depois acesse o Abaporu pela rota habitual e, dentro do repositório:

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
git pull --ff-only
source scripts/abaporu_advanced_env.sh

"$HORUS_ADV_PYTHON" -m pytest -p no:cacheprovider -q \
  tests/test_native_cache.py tests/test_ghostbuster_scale.py \
  tests/test_ghostbuster_adapted.py tests/test_advanced_campaign.py
```

Não é necessário reinstalar o ambiente, baixar pesos, preparar novamente os dados nem repetir `pilot`. Os imports locais usam o mesmo ambiente já configurado, com o checkout atualizado em `PYTHONPATH`.

Para evitar que a desconexão do terminal interrompa o encadeamento, use uma sessão persistente. Se `tmux` estiver disponível:

```bash
tmux new -As horus-cache-scale
```

Dentro da sessão:

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
bash scripts/run_advanced_abaporu.sh cache-and-scale
```

Esse comando aguarda as etapas, aproveita as concluídas e para em caso de falha. Para executar separadamente, use `cache` e, somente após sucesso, `ghost-scale`. Não execute as duas formas simultaneamente.

O controlador reconsulta os marcadores de conclusão quando os jobs desaparecem da
fila: uma tarefa pode terminar entre a leitura das pendências e a consulta ao
Slurm. Há uma tolerância de **120 segundos**, com novas consultas a cada cinco
segundos, para acomodar atraso de visibilidade no filesystem compartilhado.
O prazo é medido pelo relógio do Bash; não se inicia um novo prazo a cada
consulta. É possível configurar `HORUS_COMPLETION_GRACE_SECONDS` como um inteiro
não negativo antes de iniciar a fase (zero mantém apenas uma releitura imediata).
Somente marcadores
de sucesso compatíveis com o hash do plano permitem avançar; `COMPLETED` no
`sacct` sozinho não substitui essa verificação. Se ainda houver pendências, a
mensagem identifica a etapa e os índices que precisam ser investigados.
O worker também registra no log o caminho absoluto do marcador após gravá-lo.
Essa tolerância é operacional: não altera modelos, dados, métricas ou protocolos.

Se uma versão anterior do controlador parou apesar de todos os jobs da etapa
terem concluído, atualize o checkout e retome `cache-and-scale`. As tarefas com
marcadores válidos são preservadas. `export-scale` depende tanto de
`cache_verification.json` quanto do sumário e dos dois resultados do estudo
Ghostbuster; a conclusão do array de extração ou consolidação LM não basta para
exportar o pacote completo.

Em outro terminal, acompanhe com caminhos absolutos para evitar o problema anterior de executar checks a partir de `~`:

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
squeue -u "$USER"
bash scripts/run_advanced_abaporu.sh scale-status
sacct -u "$USER" --starttime "$(date -d '7 days ago' +%F)" \
  --format=JobID,JobName%24,State,ExitCode,Elapsed
```

Relatórios finais:

```text
results/evaluation/n2-advanced-v1/pilot_reuse.json
results/evaluation/n2-advanced-v1/cache_verification.json
results/evaluation/n2-advanced-v1/ghost_scale_v1/manifest.json
results/evaluation/n2-advanced-v1/ghost_scale_v1/level-1200/result.json
results/evaluation/n2-advanced-v1/ghost_scale_v1/level-4800/result.json
results/evaluation/n2-advanced-v1/ghost_scale_v1/summary.json
```

Após conclusão, prepare um pacote pequeno para análise:

```bash
cd /mnt/recod/homes/victor.roquetto/Benchmark-Horus
bash scripts/run_advanced_abaporu.sh export-scale
```

O pacote fica em `results/evaluation/n2-advanced-v1/scale_report/`, fora das pastas de cache ignoradas pelo Git. Transfira essa pasta ao checkout do cluster normal se for usar a autenticação Git já configurada nele. Faça commit/push de **scale_report**, depois pull no computador local. Não inclua Parquets, pesos ou journals de probabilidades.

## Decisão seguinte

Analisar crescimento de wall time, RSS e passos da busca antes de disparar o ajuste integral Ghostbuster. Não extrapolar de dois níveis para um prazo garantido, nem escolher configurações por escores de teste. Caso caiba no orçamento, executar as fases já existentes `iid`, `ood` e `compound`, seguidas dos controles e relatórios da campanha. Qualquer mudança metodológica para reduzir custo deve ser discutida e versionada.
