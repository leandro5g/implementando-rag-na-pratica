import { Neo4jVectorStore } from "@langchain/community/vectorstores/neo4j_vector";
import { RunnableSequence } from "@langchain/core/runnables";
import { ChatOpenAI } from "@langchain/openai";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";

type DebugLog = (...args: unknown[]) => void;

type params = {
  debugLog: DebugLog;
  vectorStore: Neo4jVectorStore;
  nplModel: ChatOpenAI;
  promptConfig: any;
  templateText: string;
  topK: number;
};

interface ChainState {
  question: string;
  context?: string;
  topScore?: number;
  error?: string;
  awswer?: string;
}

export class AI {
  private params: params;
  constructor(params: params) {
    this.params = params;
  }

  async retriveVectorSearchResults(input: ChainState): Promise<ChainState> {
    const vectorResults =
      await this.params.vectorStore.similaritySearchWithScore(
        input.question,
        this.params.topK,
      );

    if (!vectorResults?.length) {
      return {
        ...input,
        error: "Nenhum resultado encontrado para a pergunta.",
      };
    }

    const topScore = vectorResults[0]![1];

    const contexts = vectorResults
      .filter(([_, score]) => score >= topScore * 0.8)
      .map(([doc]) => doc.pageContent)
      .join("\n---\n");

    console.log(`[vector] ${vectorResults.length} resultados | topScore: ${topScore.toFixed(4)} | contextos usados: ${contexts.split("\n---\n").length}`);

    return {
      ...input,
      topScore,
      context: contexts,
    };
  }

  async generateNLPResponse(input: ChainState): Promise<ChainState> {
    if (input.error) {
      return input;
    }

    const responsePrompt = ChatPromptTemplate.fromTemplate(
      this.params.templateText,
    );

    const responseChain = responsePrompt
      .pipe(this.params.nplModel)
      .pipe(new StringOutputParser());

    const rawResponse = await responseChain.invoke({
      role: this.params.promptConfig.role,
      task: this.params.promptConfig.task,
      tone: this.params.promptConfig.tone,
      language: this.params.promptConfig.language,
      format: this.params.promptConfig.format,
      instructions: this.params.promptConfig.instructions,
      question: input.question, 
      context: input.context,
    })

    return {
      ...input,
      awswer: rawResponse,
    };
  }

  async answerQuestion(question: string) {
    const chain = RunnableSequence.from<ChainState, ChainState>([
      this.retriveVectorSearchResults.bind(this),
      this.generateNLPResponse.bind(this),
    ]);
    const result = await chain.invoke({ question });
    console.log(`[resposta]\n${result.awswer ?? result.error}`);
    return result;
  }
}
