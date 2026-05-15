# Conceitos de IA e LLMs — Do Zero

## 1. O que é um LLM?

LLM significa **Large Language Model** (Modelo de Linguagem Grande). É um modelo de inteligência artificial treinado em enormes quantidades de texto para entender e gerar linguagem humana.

Exemplos: GPT-4, Gemma, LLaMA, Mistral.

**Como funciona (simplificado):**
- O modelo lê bilhões de textos durante o treinamento
- Aprende padrões estatísticos entre palavras e frases
- Na hora de usar, dado um texto de entrada, ele prevê qual é o próximo token (palavra/pedaço de palavra) mais provável

---

## 2. Tipos de modelos

Aqui está onde muita confusão acontece: **nem todo modelo de IA faz a mesma coisa**.

### 2.1 Modelos de Chat / Geração de Texto

- **O que fazem:** recebem um texto e geram uma resposta em texto
- **Treinamento:** aprendem a prever o próximo token
- **Saída:** texto legível por humanos
- **Exemplos:** `gemma3n:e2b`, `llama3`, `gpt-4`, `mistral`
- **Uso:** chatbots, resumo de textos, geração de código

### 2.2 Modelos de Embedding

- **O que fazem:** recebem um texto e retornam um vetor de números
- **Treinamento:** usam técnica chamada *contrastive learning* — textos com significado similar são empurrados para perto no espaço vetorial, textos diferentes ficam distantes
- **Saída:** array de números, ex: `[0.12, -0.45, 0.78, 0.33, ...]`
- **Exemplos:** `all-MiniLM-L6-v2`, `nomic-embed-text`, `text-embedding-ada-002`
- **Uso:** busca semântica, comparação de similaridade, RAG

**Por que `gemma3n:e2b` não funciona para embedding?**
Porque ele foi treinado para gerar texto, não para produzir vetores de representação semântica. O Ollama simplesmente retorna erro 500 quando você tenta usar o endpoint `/api/embed` com um modelo que não suporta isso.

---

## 3. O que são Embeddings?

Embedding é a **representação numérica do significado** de um texto.

```
"O gato subiu no telhado"  →  [0.12, -0.45, 0.78, ...]  (384 números)
"Um felino escalou o teto" →  [0.11, -0.44, 0.79, ...]  (muito parecido!)
"A bolsa caiu na bolsa"    →  [0.91,  0.23, -0.10, ...]  (bem diferente)
```

Textos com significados parecidos produzem vetores parecidos. Isso permite fazer **busca por significado**, não apenas por palavras-chave.

### Por que são úteis?

- Busca semântica: encontrar documentos relevantes mesmo sem usar as mesmas palavras
- RAG (Retrieval-Augmented Generation): dar contexto a um LLM buscando trechos relevantes num banco vetorial
- Classificação e agrupamento de textos

---

## 4. Onde rodar os modelos?

### 4.1 Remoto (via API)

Você manda o texto para um servidor externo, ele processa e retorna o resultado.

**Vantagens:** não precisa de hardware potente, modelos grandes disponíveis  
**Desvantagens:** precisa de API key, tem custo, dados saem da sua máquina, depende de internet

**HuggingFace Inference API** é um exemplo: você chama `HuggingFaceInferenceEmbeddings` e seus textos vão para os servidores do HuggingFace.

```
Seu código → Internet → Servidores HuggingFace → resposta → Seu código
```

A mensagem `Defaulting to 'auto'` aparece quando você não especifica qual provedor de infraestrutura usar dentro do HuggingFace (eles têm vários parceiros: AWS, Azure, etc). É apenas um aviso, não erro.

### 4.2 Local

O modelo roda direto na sua máquina. Seus dados não saem, não precisa de API key.

**Ferramentas para rodar local:**

| Ferramenta | O que é | Como usar |
|---|---|---|
| **Ollama** | Gerenciador de modelos locais | `ollama pull nomic-embed-text` |
| **@xenova/transformers** | Roda modelos ONNX no Node.js | Import direto no código |
| **@huggingface/transformers** | Versão mais nova do acima | Import direto no código |

---

## 5. HuggingFace — Remoto vs Local

Esta foi uma das principais confusões do projeto:

| Classe | Onde roda | Precisa de API key? | Pacote |
|---|---|---|---|
| `HuggingFaceInferenceEmbeddings` | **Remoto** (servidores HF) | Sim (ou tier gratuito limitado) | `@langchain/community` |
| `HuggingFaceTransformersEmbeddings` | **Local** (sua máquina) | Não | `@langchain/community` + `@xenova/transformers` |

**`HuggingFaceTransformersEmbeddings`** baixa o modelo no primeiro uso e cacheia localmente. A partir daí, funciona offline.

---

## 6. Ollama

Ollama é uma ferramenta que permite baixar e rodar modelos de IA localmente com facilidade.

```bash
ollama pull nomic-embed-text   # baixa modelo de embedding
ollama pull gemma3n:e2b        # baixa modelo de chat
ollama serve                   # sobe o servidor local na porta 11434
ollama list                    # lista modelos baixados
```

O LangChain se conecta ao Ollama via HTTP local:
```
Seu código → http://localhost:11434 → Ollama → modelo local → resposta
```

**Importante:** nem todo modelo no Ollama suporta o endpoint de embedding. Use modelos dedicados como `nomic-embed-text` ou `mxbai-embed-large`.

---

## 7. Formato ONNX

Quando você usa `@xenova/transformers` localmente no Node.js, os modelos precisam estar no formato **ONNX** — um formato otimizado para inferência (uso do modelo, não treinamento).

Por isso os modelos têm o prefixo `Xenova/` ou `onnx-community/` no HuggingFace — são versões convertidas para ONNX:

```
Xenova/all-MiniLM-L6-v2   ← versão ONNX do all-MiniLM-L6-v2 original
```

---

## 8. O projeto: o que está acontecendo

```
PDF → chunks de texto → embeddings → Neo4j (banco vetorial)
                                           ↓
                              busca semântica futura
```

1. **PDF é carregado** e dividido em pedaços (chunks) de ~1000 caracteres
2. **Cada chunk vira um embedding** — vetor numérico representando seu significado
3. **Vetores são salvos no Neo4j** com índice vetorial
4. **Na busca:** a pergunta do usuário também vira embedding e o banco encontra os chunks mais similares
5. **Esses chunks são passados como contexto** para um LLM gerar a resposta final (isso é RAG)

---

## 9. Solução final do projeto

```typescript
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/hf_transformers";

const embeddings = new HuggingFaceTransformersEmbeddings({
  model: "Xenova/all-MiniLM-L6-v2", // ~25MB, baixa uma vez, fica em cache
});
```

- Roda 100% local
- Sem API key
- Modelo dedicado para embeddings
- Formato ONNX compatível com Node.js

---

## 10. Glossário rápido

| Termo | Significado |
|---|---|
| **LLM** | Modelo de linguagem grande (gera texto) |
| **Embedding** | Vetor numérico representando o significado de um texto |
| **Token** | Unidade básica de texto que o modelo processa (~0.75 palavras) |
| **Inference** | Usar o modelo (vs treinar) |
| **RAG** | Retrieval-Augmented Generation — buscar contexto antes de gerar resposta |
| **ONNX** | Formato de modelo otimizado para inferência local |
| **API key** | Chave de autenticação para usar serviços remotos |
| **Contrastive learning** | Técnica de treino que aproxima textos similares no espaço vetorial |
| **Chunk** | Pedaço de texto após dividir um documento grande |
| **Banco vetorial** | Banco de dados otimizado para busca por similaridade de vetores |
