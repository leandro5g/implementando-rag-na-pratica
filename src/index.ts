import { CONFIG } from "./config.ts";
import { DocumentProcessor } from "./documentProcessor.ts";
import { Neo4jVectorStore } from "@langchain/community/vectorstores/neo4j_vector";
// HuggingFaceTransformersEmbeddings roda o modelo LOCALMENTE via @xenova/transformers
// na primeira execução baixa o modelo Xenova/all-MiniLM-L6-v2 (~25MB) e cacheia
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/hf_transformers";
import { displayResults } from "./util.ts";
import { ChatOpenAI } from "@langchain/openai";
import { AI } from "./IA.ts";
import { writeFile, mkdir } from "node:fs/promises";

let _neo4jVectorStore: any; // placeholder para futura implementação do Neo4jVectorStore

async function clearAll(vectorStore: Neo4jVectorStore, nodeLabel: string) {
  await vectorStore.query(`MATCH (n:${nodeLabel}) DETACH DELETE n`);
}

try {
  // loga as configs carregadas do .env para confirmar que estão corretas

  // DocumentProcessor encapsula o carregamento e divisão do PDF em chunks
  const documentProcessor = new DocumentProcessor(
    CONFIG.pdf.path, // caminho do PDF (./tensores.pdf)
    CONFIG.textSplitter, // chunkSize: 1000, chunkOverlap: 200
  );

  // lê o PDF e divide em pedaços de ~1000 caracteres com 200 de sobreposição
  // sobreposição evita perder contexto nas bordas de cada chunk
  const document = await documentProcessor.loadAndSplitDocument();

  // instancia o modelo de embedding local — converte texto em vetor de números
  // all-MiniLM-L6-v2 gera vetores de 384 dimensões, rápido e leve
  const embeddings = new HuggingFaceTransformersEmbeddings({
    model: "Xenova/all-MiniLM-L6-v2",
  });

  const nlp = new ChatOpenAI({
    temperature: CONFIG.openRouter.temperature,
    maxRetries: CONFIG.openRouter.maxRetries,
    modelName: CONFIG.openRouter.nlpModel,
    openAIApiKey: CONFIG.openRouter.apiKey,
    configuration: {
      baseURL: CONFIG.openRouter.url,
      defaultHeaders: CONFIG.openRouter.defaultHeaders,
    },
  });

  // converte os textos para vetores numéricos (embeddings)
  // entrada: array de strings → saída: array de arrays de números
  // ex: ["Leandro"] → [[0.12, -0.45, 0.78, ...]] (384 números)
  // const response = await embeddings.embedDocuments(["Leandro"])
  // console.log("🚀 ~ response:", response)

  _neo4jVectorStore = await Neo4jVectorStore.fromExistingGraph(
    embeddings,
    CONFIG.neo4j,
  );

  clearAll(_neo4jVectorStore, CONFIG.neo4j.nodeLabel);

  for (const doc of document) {
    await _neo4jVectorStore.addDocuments([doc]);
  }

  const questions = ["O que significa treinar uma rede neural?"];

  const ai = new AI({
    debugLog: console.log,
    vectorStore: _neo4jVectorStore,
    nplModel: nlp,
    promptConfig: CONFIG.promptConfig,
    templateText: CONFIG.templateText,
    topK: CONFIG.similarity.topK,
  });

  for (const question of questions) {
    console.log(`Pergunta: ${question}`);

    const result = await ai.answerQuestion(question);

    if (result.error) {
      console.log(`Erro: ${result.error}`);
      continue;
    } else {
      console.log(`Resposta: ${result.awswer}`);
      await mkdir("./outputs/results", { recursive: true });
      await writeFile(
        `./outputs/results/${question.slice(0, 20).replace(/\s/g, "_")}.txt`,
        `Pergunta: ${question}\n\nResposta: ${result.awswer}\n\nContexto:\n${result.context}`,
      );
    }
  }
} catch (error) {
  console.log("🚀 ~ error:", error);
}
