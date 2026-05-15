# RAG com Neo4j e OpenRouter

Pipeline de perguntas e respostas sobre documentos PDF usando embeddings locais, Neo4j como banco vetorial e LLM via OpenRouter.

## O que faz

1. Carrega um PDF (`tensores.pdf`)
2. Divide o texto em chunks de ~1000 caracteres com 200 de sobreposição
3. Converte cada chunk em embedding (vetor de 384 números) usando modelo local
4. Salva os vetores no Neo4j
5. Para cada pergunta, busca os chunks mais similares e gera uma resposta com o LLM
6. Salva a resposta em `outputs/results/`

```
PDF → chunks → embeddings → Neo4j
                                ↑
               pergunta → similaritySearch → contexto → LLM → resposta
```

## Pré-requisitos

- Node.js v22
- Docker
- Conta no [OpenRouter](https://openrouter.ai) com créditos

## Instalação

```bash
yarn install
```

## Configuração

Ajuste o `.env` com suas chaves:

| Variável | Descrição | Padrão |
|---|---|---|
| `NLP_MODEL` | Modelo LLM no OpenRouter | `google/gemini-2.0-flash-001` |
| `OPENROUTER_API_KEY` | Chave da API do OpenRouter | — |
| `OPENROUTER_SITE_URL` | URL do seu site (opcional) | — |
| `OPENROUTER_SITE_NAME` | Nome do seu site (opcional) | — |
| `NEO4J_URI` | URI do banco Neo4j | `bolt://localhost:7687` |
| `NEO4J_USER` | Usuário | `neo4j` |
| `NEO4J_PASSWORD` | Senha | `password` |
| `NEO4J_DATABASE` | Nome do banco | `neo4j` |
| `NEO4J_VECTOR_THRESHOLD` | Threshold mínimo de similaridade | `0.9` |

## Infraestrutura

```bash
yarn infra:up    # sobe o Neo4j via Docker
yarn infra:down  # derruba e limpa os volumes
```

Neo4j Browser disponível em `http://localhost:7474` (usuário: `neo4j`, senha: `password`).

## Executando

```bash
yarn dev    # com watch (reinicia ao salvar)
yarn start  # execução única
```

Na primeira execução o modelo `Xenova/all-MiniLM-L6-v2` (~25MB) é baixado e cacheado automaticamente.

## Estrutura

```
src/
├── index.ts              # pipeline principal
├── config.ts             # configurações centralizadas (lê do .env)
├── documentProcessor.ts  # carrega PDF e divide em chunks
├── IA.ts                 # busca vetorial + geração de resposta com LLM
└── util.ts               # formatação dos resultados no terminal
prompts/
├── answerPrompt.json     # configuração do prompt (role, task, tone, etc.)
└── template.txt          # template da mensagem enviada ao LLM
outputs/results/          # respostas geradas salvas automaticamente
tensores.pdf              # documento de entrada
docker-compose.yml        # Neo4j + plugin APOC
```

## Modelo de embedding

Usa `Xenova/all-MiniLM-L6-v2` rodando **100% local** via `@xenova/transformers`:
- Sem API key
- Vetores de 384 dimensões
- Rápido e leve (~25MB)

## LLM

Usa o modelo configurado em `NLP_MODEL` via [OpenRouter](https://openrouter.ai), que permite trocar de modelo sem mudar o código. Padrão: `google/gemini-2.0-flash-001`.
