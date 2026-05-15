import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import type { TextSplitterConfig } from "./config.ts";

export class DocumentProcessor {
  private pdfPath: string;
  private textSplitterConfig: TextSplitterConfig;

  constructor(pdfPath: string, textSplitterConfig: TextSplitterConfig) {
    this.pdfPath = pdfPath;
    this.textSplitterConfig = textSplitterConfig;
  }

  async loadAndSplitDocument(): Promise<string[]> {
    // PDFLoader lê o arquivo PDF e extrai o texto de cada página como um Document
    const loader = new PDFLoader(this.pdfPath);
    const rowDocuments = await loader.load();

    // RecursiveCharacterTextSplitter divide textos grandes em chunks menores
    // tenta quebrar por parágrafo → frase → palavra até atingir o chunkSize
    // chunkOverlap mantém N caracteres do chunk anterior no próximo (preserva contexto)
    const splitter = new RecursiveCharacterTextSplitter(
      this.textSplitterConfig,
    );

    // splitDocuments recebe Documents (texto + metadados) e retorna chunks menores
    // cada chunk herda os metadados do documento original (página, fonte)
    const documents = await splitter.splitDocuments(rowDocuments);

    // normaliza os metadados mantendo apenas source (caminho do arquivo) e pageNumber
    return documents.map((doc) => ({
      ...doc,
      metadata: {
        source: doc.metadata.source!,
        pageNumber: doc.metadata.pageNumber as string,
      },
    }));
  }
}
