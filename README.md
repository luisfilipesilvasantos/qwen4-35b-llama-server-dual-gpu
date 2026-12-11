# Qwen4-35B-A3B no llama-server com Dual GPU (RTX 5060 Ti + RTX 3060) — Windows

Guia de setup e troubleshooting para correr um modelo GGUF grande (Qwen4-35B-A3B,
MoE) em duas GPUs NVIDIA consumer no Windows, usando `llama-server` (llama.cpp),
com contexto de 131072 tokens — necessário para ferramentas agentic como o
Claude Code, que enviam o system prompt + definições de tools completas em
cada pedido.

Este documento resume problemas reais encontrados e as respetivas soluções,
para referência futura.

> Versão em inglês: https://github.com/luisfilipesilvasantos/qwen4-35b-llama-server-dual-gpu-english

## Hardware

- **RTX 5060 Ti 16GB** (Blackwell, sm_120) — slot PCIEX16_1, também faz vídeo
  (desktop, browsers)
- **RTX 3060 12GB** — slot PCIEX16_2, headless (sem saída de vídeo)
- Windows 11, driver NVIDIA com modelo WDDM
- `llama-server.exe` (build b10144, CUDA 13.3)
- Modelo: `Qwen4-35B-A3B-UD-IQ3_S` (GGUF, quant i-quant)

## Problema 1 — Ordem das GPUs invertida

### Sintoma

`nvidia-smi -L` e o `nvidia-smi` por defeito mostram a RTX 3060 como `GPU 0` e
a RTX 5060 Ti como `GPU 1`. Mas scripts com:

```bat
set CUDA_VISIBLE_DEVICES=0,1
```

combinados com um `--tensor-split` que assume que a GPU 0 é a maior
(`--tensor-split 15,11` ou `13,9`), acabam por dar a fatia **maior** de VRAM à
**3060 (12GB)**, não à 5060 Ti (16GB). Resultado: falta de memória, lentidão
extrema, ou falha a carregar o modelo.

### Diagnóstico

```powershell
nvidia-smi -L
```

Confirma qual UUID corresponde a cada GPU física.

### Solução

Forçar a ordem por UUID explícito, em vez de confiar na ordem que o
`nvidia-smi`/driver reporta por omissão:

```bat
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=GPU-<uuid-da-5060-ti>,GPU-<uuid-da-3060>
```

Substitui os UUIDs pelos da tua própria máquina (obtidos com `nvidia-smi -L`).
Esta linha tem de vir **antes** da chamada ao `llama-server.exe` no `.bat`.

> **Nota:** se usares um launcher JSON (ex: Strata HotRod) com um campo `"gpu":
> [idx_a, idx_b]`, os índices aí referem-se à ordem **depois** de aplicado o
> `CUDA_VISIBLE_DEVICES` acima. Se mudares a ordem das GPUs no `.bat`, revê
> também esse campo no JSON, ou vais voltar a inverter sem perceber.

## Problema 2 — OOM nos compute buffers (falta ~1GB)

### Sintoma

```
ggml_backend_cuda_buffer_type_alloc_buffer: allocating ... cudaMalloc failed: out of memory
graph_reserve: failed to allocate compute buffers
```

Isto **não** é o peso do modelo nem a KV cache a falhar — é o buffer de
computação (ativações intermédias durante o forward pass), tipicamente um
défice pequeno (ordem de ~1GB).

### Causa real (no nosso caso)

Era sintoma secundário do Problema 1 — com a ordem das GPUs trocada, a
distribuição de VRAM ficava desequilibrada ao ponto de nem o compute buffer
caber. Resolveu-se ao corrigir a ordem das GPUs.

### Causa possível (genérica)

Se persistir mesmo com a ordem de GPU correta: reduzir `-ub` (ubatch size),
que controla diretamente o tamanho destes buffers.

## Problema 3 — "CUDA Sysmem Fallback" (verificação, não foi a causa final)

No Windows, desde o driver 536.40+, existe uma funcionalidade que permite à
GPU "transbordar" para RAM do sistema via PCIe quando a VRAM esgota, **sem dar
erro** — só fica lento (ordens de magnitude mais lento que VRAM nativa).

### Como verificar

NVIDIA Control Panel → Manage 3D Settings → Global Settings → **"CUDA -
Sysmem Fallback Policy"**.

- **Driver Default / Prefer Sysmem Fallback**: permite fallback silencioso
  para RAM — pode mascarar problemas de VRAM insuficiente como "lentidão
  inexplicável" em vez de um erro claro.
- **Prefer No Sysmem Fallback**: força um erro explícito de OOM quando a VRAM
  não chega, em vez de degradar silenciosamente. **Recomendado para
  diagnóstico** — se o modelo carrega e corre bem com esta opção, sabes que
  está tudo genuinamente em VRAM.

No nosso caso, esta política já estava em "Prefer No Sysmem Fallback" e não
era a causa do problema de desempenho que se seguiu — mas vale sempre a pena
confirmar este ponto primeiro, porque descarta uma classe inteira de
problemas.

## Problema 4 — Ping-pong entre GPUs (o problema principal)

### Sintoma

Prefill rápido (~2000-3000 tok/s) nos primeiros ~27k tokens de contexto, e
depois um colapso abrupto para ~25-50 tok/s (não uma degradação gradual — um
penhasco).

### Diagnóstico

Monitorizar as duas GPUs durante o pedido:

```powershell
nvidia-smi --query-gpu=index,name,utilization.gpu,clocks.sm,clocks.mem,power.draw,memory.used --format=csv -l 1
```

**Sinal do problema:** as duas GPUs nunca trabalham ao mesmo tempo — uma vai a
~99% enquanto a outra fica a 0-2%, alternando, com pausas longas entre
turnos. Isto indica processamento **sequencial** entre as duas placas, não
paralelo.

**Sinal de que está resolvido:** ambas as GPUs com utilização alta (60-90%+)
**simultaneamente**, clocks estáveis em boost (SM ~1900-2800 MHz consoante a
placa).

### Causa

O llama.cpp tenta usar *pipeline parallelism* entre GPUs (uma GPU calcula a
camada N enquanto a outra já prepara a N+1, escondendo a latência de
transferência via PCIe). Isto exige buffers extra. Se não houver memória
suficiente para esses buffers, o mecanismo é **desativado silenciosamente**
a meio da execução — sinal disto no log, numa tentativa anterior que chegou a
falhar:

```
sched_reserve: compute buffer allocation failed, retrying without pipeline parallelism
```

Sem pipeline parallelism, cada GPU tem de esperar pela outra a cada
transição de camada — daí o colapso de desempenho.

### Tentativa que NÃO funcionou

`--split-mode row` (em vez do `layer` por defeito) falhou com:

```
error loading model: device CUDA0 does not support split buffers
```

Quants i-quant (como `IQ3_S`) não têm suporte implementado para este modo no
llama.cpp. Não vale a pena insistir nesta via com este tipo de quant.

### Solução que funcionou

Reduzir `-ub` (tamanho do micro-batch de processamento) para libertar memória
suficiente para o pipeline parallelism se manter ativo durante todo o
processamento:

```diff
- -ub 1024
+ -ub 256
```

Isto custa um pouco de velocidade de topo (de ~2900 para ~2000 tok/s de
prefill), mas elimina o colapso — resultado final muito melhor em pedidos
longos (contexto perto de 131k).

## Script final funcional

```bat
@echo off
REM QWEN4-35B-A3B - LLAMA SERVER (CHAT RAPIDO / CLAUDE CODE)
REM RTX 5060 Ti 16GB (GPU 0) + RTX 3060 12GB (GPU 1)
REM CUDA_DEVICE_ORDER + UUIDs garantem a ordem correta das GPUs.
REM -ub 256 mantém o pipeline parallelism ativo entre as duas GPUs
REM (ver secção "Problema 4" no tutorial).

set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=GPU-<uuid-5060-ti>,GPU-<uuid-3060>

set LLAMA=C:\caminho\para\llama-server.exe
set MODEL=D:\caminho\para\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf
set PORT=8080

echo CUDA_VISIBLE_DEVICES=%CUDA_VISIBLE_DEVICES%
echo 0 = RTX 5060 Ti, 1 = RTX 3060
echo Servidor: http://127.0.0.1:%PORT%
echo.

"%LLAMA%" ^
  --model "%MODEL%" ^
  --alias "claude-sonnet-4-6" ^
  --jinja ^
  --host 127.0.0.1 ^
  --port %PORT% ^
  -ngl 99 ^
  --tensor-split 13,9 ^
  -c 131072 ^
  -np 1 ^
  -b 1024 ^
  -ub 256 ^
  -fa on ^
  --cache-type-k q8_0 ^
  --cache-type-v q8_0 ^
  --reasoning-effort off ^
  --temp 0.2 ^
  --top-p 0.95 ^
  --metrics

pause
```

## Checklist de troubleshooting (ordem recomendada)

1. **Confirmar UUIDs das GPUs**: `nvidia-smi -L`. Garantir que
   `CUDA_VISIBLE_DEVICES` usa UUIDs, não índices, e que a GPU maior vem
   primeiro (combinando com a ordem do `--tensor-split`).
2. **Confirmar que o servidor carrega sem erro** de OOM no arranque. Se
   falhar aqui, o problema é VRAM insuficiente para o modelo+contexto+cache
   pedidos — reduzir `--cache-type-k/v` para `q4_0`, ou baixar o contexto, ou
   usar um quant mais pequeno do modelo.
3. **Verificar a política de CUDA Sysmem Fallback** no NVIDIA Control Panel.
   Pôr em "Prefer No Sysmem Fallback" durante o diagnóstico, para qualquer
   problema de VRAM dar erro explícito em vez de degradar silenciosamente.
4. **Monitorizar as duas GPUs durante um pedido real** com `nvidia-smi
   --query-gpu=...-l 1`. Se uma GPU ficar perto de 0% enquanto a outra está
   perto de 100%, alternando — é o problema de ping-pong/pipeline
   parallelism. Reduzir `-ub` (experimentar 512, depois 256, depois 128).
5. **Esperar pelo arranque completo** antes de mandar pedidos — só depois de
   ver no log:
   ```
   server_run_i: model loaded
   server_on_li: listening on http://127.0.0.1:8080
   ```
   Contextos de 131072 demoram mais a inicializar que contextos pequenos.
6. A **primeira mensagem** de uma sessão é sempre a mais lenta, porque inclui
   o prefill completo do system prompt + definições de tools (no caso do
   Claude Code, tipicamente ~120-130k tokens). Mensagens seguintes na mesma
   sessão reaproveitam esse prefixo já processado e são muito mais rápidas.

## Notas sobre o alias "claude-sonnet-4-6"

O `--alias` e o `--api-key` nestes scripts servem para o `llama-server`
expor-se como se fosse a API da Anthropic (o llama-server suporta uma rota
compatível com a Anthropic Messages API, além da API OpenAI-compatible),
permitindo apontar ferramentas como o Claude Code para o modelo local em vez
do serviço cloud. O nome do alias é arbitrário — não faz o modelo local
comportar-se como o modelo real, serve só de identificador.

## Limitações conhecidas deste setup

- Duas GPUs consumer sem NVLink, ligadas por PCIe, geridas pelo WDDM no
  Windows, têm overhead de sincronização inerente a qualquer esquema de
  split entre GPUs. O ajuste de `-ub` reduz este overhead mas não o elimina
  por completo.
- A RTX 5060 Ti também serve o ambiente de desktop (browsers, compositor do
  Windows). A VRAM livre reportada em repouso pode flutuar com o uso normal
  do computador, reduzindo a margem disponível para o LLM. Fechar
  browsers/desativar aceleração por hardware neles antes de sessões longas
  ajuda a manter margem estável.
- Tempos de resposta de vários minutos para a primeira mensagem de uma
  sessão com contexto perto de 131k são esperados neste hardware — não
  indicam, por si só, um problema a corrigir.
