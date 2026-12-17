import React, { useState, useRef, useEffect, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Code,
  Upload,
  Send,
  BrainCircuit,
  FileText,
  Loader2,
  Bot,
  User,
  Trash2,
  Zap,
  Network,
  MessageSquare,
  BookOpen,
  RotateCcw,
  KeyRound,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import * as pdfjsLib from 'pdfjs-dist';
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import { KnowledgeGraph3D, type GraphNode, type GraphLink } from './KnowledgeGraph3D';

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

interface SourceCitation {
  source: string;
  chunk_index: number;
  similarity: number;
  snippet: string;
}

interface ChatMessage {
  id: number;
  role: 'bot' | 'user';
  text: string;
  latency_ms?: number;
  sources?: SourceCitation[];
}

interface DocItem {
  name: string;
  size: string;
  chunks?: number;
}

const MAX_BROWSER_CHUNKS = 100;

const DEFAULT_NODES: GraphNode[] = [
  {
    id: 'doc::SecondBrain_Architecture.md',
    label: 'SecondBrain_Architecture.md',
    type: 'document',
    source: 'SecondBrain_Architecture.md',
    preview: 'Sample knowledge base note — upload your own PDF, Markdown, or TXT files in the sidebar.',
    x: 0,
    y: 0,
    z: 0,
  },
  {
    id: 'chunk_0',
    label: 'SecondBrain_Architecture.md #1',
    type: 'chunk',
    source: 'SecondBrain_Architecture.md',
    chunk_index: 0,
    preview:
      'Second Brain splits uploaded .pdf, .md, and .txt files into overlapping word-boundary chunks of up to 1,000 characters with a 200-character overlap to preserve cross-sentence context.',
    fullText:
      'Second Brain splits uploaded .pdf, .md, and .txt files into overlapping word-boundary chunks of up to 1,000 characters with a 200-character overlap to preserve cross-sentence context.',
    x: 8.5,
    y: 2.5,
    z: 0,
  },
  {
    id: 'chunk_1',
    label: 'SecondBrain_Architecture.md #2',
    type: 'chunk',
    source: 'SecondBrain_Architecture.md',
    chunk_index: 1,
    preview:
      'When connected to the local FastAPI backend, ChromaDB embeds chunks with 384-dimensional all-MiniLM-L6-v2 vectors inside an HNSW index configured with cosine distance.',
    fullText:
      'When connected to the local FastAPI backend, ChromaDB embeds chunks with 384-dimensional all-MiniLM-L6-v2 vectors inside an HNSW index configured with cosine distance.',
    x: -2.6,
    y: -2.2,
    z: 8.1,
  },
  {
    id: 'chunk_2',
    label: 'SecondBrain_Architecture.md #3',
    type: 'chunk',
    source: 'SecondBrain_Architecture.md',
    chunk_index: 2,
    preview:
      'When opened standalone on GitHub Pages without a local server, the frontend parses PDFs in-browser with Mozilla PDF.js and ranks chunks using TF-IDF cosine similarity.',
    fullText:
      'When opened standalone on GitHub Pages without a local server, the frontend parses PDFs in-browser with Mozilla PDF.js and ranks chunks using TF-IDF cosine similarity.',
    x: -6.9,
    y: 1.8,
    z: -4.2,
  },
  {
    id: 'chunk_3',
    label: 'SecondBrain_Architecture.md #4',
    type: 'chunk',
    source: 'SecondBrain_Architecture.md',
    chunk_index: 3,
    preview:
      'If a Groq API key is configured on the local backend (or provided by the user in the browser), the retrieved context chunks are passed to Groq LLMs for grounded answers with chunk citations.',
    fullText:
      'If a Groq API key is configured on the local backend (or provided by the user in the browser), the retrieved context chunks are passed to Groq LLMs for grounded answers with chunk citations.',
    x: 3.1,
    y: -1.5,
    z: -7.9,
  },
];

const DEFAULT_LINKS: GraphLink[] = [
  { source: 'doc::SecondBrain_Architecture.md', target: 'chunk_0', strength: 0.9 },
  { source: 'doc::SecondBrain_Architecture.md', target: 'chunk_1', strength: 0.9 },
  { source: 'doc::SecondBrain_Architecture.md', target: 'chunk_2', strength: 0.9 },
  { source: 'doc::SecondBrain_Architecture.md', target: 'chunk_3', strength: 0.9 },
];

/**
 * Real client-side PDF & text parser using Mozilla pdf.js (`pdfjs-dist`)
 * so uploading `.pdf` files on GitHub Pages extracts clean readable text (never `%PDF-1.4` binary bytes!).
 */
async function extractReadableTextFromFile(file: File): Promise<string> {
  if (file.name.toLowerCase().endsWith('.pdf')) {
    const buffer = await file.arrayBuffer();
    const pdf = await pdfjsLib.getDocument({ data: buffer }).promise;
    const pagesText: string[] = [];
    for (let pageNum = 1; pageNum <= pdf.numPages; pageNum++) {
      const page = await pdf.getPage(pageNum);
      const content = await page.getTextContent();
      const strings = content.items
        .map((item) => ('str' in item ? item.str : ''))
        .filter(Boolean);
      pagesText.push(strings.join(' '));
    }
    return pagesText.join('\n\n').replace(/\s+/g, ' ').trim();
  }
  const raw = await file.text();
  return raw.replace(/\s+/g, ' ').trim();
}

function chunkCleanText(text: string, chunkSize = 950, overlap = 180): string[] {
  if (!text) return [];
  const chunks: string[] = [];
  let start = 0;
  while (start < text.length) {
    let end = Math.min(text.length, start + chunkSize);
    if (end < text.length) {
      const lastSpace = text.lastIndexOf(' ', end);
      if (lastSpace > start + chunkSize * 0.6) {
        end = lastSpace;
      }
    }
    const slice = text.slice(start, end).trim();
    if (slice) chunks.push(slice);
    if (end >= text.length) break;
    start = Math.max(start + 1, end - overlap);
  }
  return chunks;
}

const BROWSER_STOP_WORDS = new Set([
  'the', 'and', 'for', 'with', 'from', 'that', 'this', 'using', 'into', 'your',
  'are', 'was', 'were', 'have', 'has', 'had', 'what', 'when', 'where', 'how', 'why',
  'can', 'will', 'about', 'any', 'all', 'its', 'you', 'our', 'not',
]);

/**
 * Browser TF-IDF cosine retrieval fallback when the local FastAPI + ChromaDB server is offline.
 */
async function runBrowserFallbackSearch(
  query: string,
  nodes: GraphNode[],
  groqApiKey: string
): Promise<{ reply: string; retrieval_latency_ms: number; sources: SourceCitation[] }> {
  const t0 = performance.now();
  const chunks = nodes.filter((n) => n.type === 'chunk');

  const tokenize = (s: string) =>
    s
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((w) => w.length >= 2 && !BROWSER_STOP_WORDS.has(w));

  const chunkTokensList = chunks.map((c) => {
    const body = c.fullText || c.preview;
    return { chunk: c, body, tokens: tokenize(body + ' ' + c.label) };
  });

  // Document frequency across loaded chunks for true TF-IDF weighting
  const df = new Map<string, number>();
  for (const item of chunkTokensList) {
    for (const term of new Set(item.tokens)) {
      df.set(term, (df.get(term) || 0) + 1);
    }
  }
  const nDocs = Math.max(1, chunkTokensList.length);
  const idf = (term: string) => Math.log((nDocs + 1) / ((df.get(term) || 0) + 1)) + 1;

  const qVec = new Map<string, number>();
  for (const t of tokenize(query)) {
    qVec.set(t, (qVec.get(t) || 0) + idf(t));
  }

  const scored = chunkTokensList.map(({ chunk, body, tokens }) => {
    const tf = new Map<string, number>();
    for (const t of tokens) {
      tf.set(t, (tf.get(t) || 0) + 1);
    }
    let dot = 0;
    let qNorm = 0;
    let cNorm = 0;
    qVec.forEach((qw, term) => {
      qNorm += qw * qw;
      const cw = (tf.get(term) || 0) * idf(term);
      dot += qw * cw;
    });
    tf.forEach((count, term) => {
      const cw = count * idf(term);
      cNorm += cw * cw;
    });

    const cosine = qNorm > 0 && cNorm > 0 ? dot / (Math.sqrt(qNorm) * Math.sqrt(cNorm)) : 0;
    const similarity = Number((cosine * 100).toFixed(1));
    return { chunk, body, similarity, cosine };
  });

  const matched = scored
    .filter((s) => s.cosine > 0)
    .sort((a, b) => b.cosine - a.cosine)
    .slice(0, 4);
  const latency_ms = Number((performance.now() - t0).toFixed(2));

  const sources: SourceCitation[] = matched.map((item) => ({
    source: item.chunk.source,
    chunk_index: item.chunk.chunk_index ?? 0,
    similarity: item.similarity,
    snippet: item.chunk.preview,
  }));

  const contextStr = matched
    .map(
      (item) =>
        `[Source: ${item.chunk.source}, Chunk #${(item.chunk.chunk_index ?? 0) + 1}]\n${item.body}`
    )
    .join('\n\n');

  if (groqApiKey.trim()) {
    const systemPrompt =
      "You are 'Second Brain', a retrieval-augmented knowledge assistant. " +
      "Use the retrieved context chunks below to answer the user's question accurately and concisely in Markdown. " +
      'Cite the source document name and Chunk # when referencing facts from the context.\n\n' +
      `Retrieved Context:\n${contextStr || 'No matching chunks found in loaded documents.'}`;

    const models = ['llama-3.3-70b-versatile', 'openai/gpt-oss-120b', 'openai/gpt-oss-20b'];
    for (const model of models) {
      try {
        const res = await fetch('https://api.groq.com/openai/v1/chat/completions', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${groqApiKey.trim()}`,
          },
          body: JSON.stringify({
            model,
            messages: [
              { role: 'system', content: systemPrompt },
              { role: 'user', content: query },
            ],
            temperature: 0.3,
            max_tokens: 1024,
          }),
        });
        if (res.ok) {
          const json = await res.json();
          const content = json.choices?.[0]?.message?.content;
          if (content) {
            return { reply: content, retrieval_latency_ms: latency_ms, sources };
          }
        }
      } catch {
        // try next model
      }
    }
  }

  if (matched.length === 0) {
    return {
      reply:
        `**[Browser TF-IDF Keyword Search — \`${latency_ms} ms\`]**\n\n` +
        `No matching keywords were found for **"${query}"** across the currently loaded chunks. ` +
        `Try more specific terms from your uploaded files or connect your local FastAPI + ChromaDB server for semantic vector search.`,
      retrieval_latency_ms: latency_ms,
      sources: [],
    };
  }

  const bulletLines = matched
    .slice(0, 3)
    .map(
      (item) =>
        `- **${item.chunk.source} (Chunk #${(item.chunk.chunk_index ?? 0) + 1} — ${item.similarity}% TF-IDF match):**\n  > ${item.body.slice(0, 320)}${item.body.length > 320 ? '…' : ''}`
    )
    .join('\n\n');

  return {
    reply:
      `**[Browser TF-IDF Keyword Search — \`${latency_ms} ms\`]**\n\n` +
      `${bulletLines}\n\n` +
      `*Running in standalone browser mode. Start the local FastAPI backend for ChromaDB vector search or click **🔑 Set Groq Key** for LLM answers.*`,
    retrieval_latency_ms: latency_ms,
    sources,
  };
}

function App() {
  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    try {
      const saved = localStorage.getItem('sb_messages');
      if (saved && !saved.includes('%PDF-')) {
        return JSON.parse(saved);
      }
    } catch {
      // ignore corrupted storage
    }
    return [
      {
        id: 1,
        role: 'bot',
        text: 'Hello! I am your **Second Brain**. Upload any `.pdf`, `.md`, or `.txt` document in the sidebar, explore the **3D Knowledge Graph**, and ask me anything!',
      },
    ];
  });

  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [files, setFiles] = useState<DocItem[]>([
    { name: 'SecondBrain_Architecture.md', size: '0.8 KB (4 chunks)', chunks: 4 },
  ]);
  const [isUploading, setIsUploading] = useState(false);
  const [activeTab, setActiveTab] = useState<'split' | 'graph' | 'chat'>('split');
  const [graphData, setGraphData] = useState<{ nodes: GraphNode[]; links: GraphLink[] }>({
    nodes: DEFAULT_NODES,
    links: DEFAULT_LINKS,
  });
  const [activeSourceKeys, setActiveSourceKeys] = useState<string[]>([]);
  const [lastLatency, setLastLatency] = useState<number | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [groqKey, setGroqKey] = useState<string>(() => localStorage.getItem('sb_groq_key') || '');
  const [showKeyModal, setShowKeyModal] = useState<boolean>(false);
  const [keyDraft, setKeyDraft] = useState<string>('');
  const chatContainerRef = useRef<HTMLDivElement>(null);

  const apiUrl = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

  const scrollToBottom = () => {
    const el = chatContainerRef.current;
    if (el) {
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    }
  };

  const fetchBackendState = useCallback(async () => {
    try {
      const [docsRes, graphRes] = await Promise.all([
        fetch(`${apiUrl}/documents`),
        fetch(`${apiUrl}/graph`),
      ]);
      if (docsRes.ok) {
        setBackendOnline(true);
        const docsJson = await docsRes.json();
        if (Array.isArray(docsJson.documents) && docsJson.documents.length > 0) {
          setFiles(docsJson.documents);
        }
      }
      if (graphRes.ok) {
        setBackendOnline(true);
        const graphJson = await graphRes.json();
        if (Array.isArray(graphJson.nodes) && graphJson.nodes.length > 0) {
          setGraphData({
            nodes: graphJson.nodes,
            links: graphJson.links || [],
          });
        }
      }
    } catch {
      setBackendOnline(false);
    }
  }, [apiUrl]);

  useEffect(() => {
    window.scrollTo(0, 0);
    fetchBackendState();
  }, [fetchBackendState]);

  useEffect(() => {
    localStorage.setItem('sb_messages', JSON.stringify(messages));
    scrollToBottom();
  }, [messages]);

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;

    const queryText = input;
    const userMessage: ChatMessage = { id: Date.now(), role: 'user', text: queryText };
    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setIsTyping(true);

    try {
      const res = await fetch(`${apiUrl}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: queryText }),
      });
      if (!res.ok) throw new Error('Backend HTTP error');
      const data = await res.json();
      setBackendOnline(true);
      if (typeof data.retrieval_latency_ms === 'number') {
        setLastLatency(data.retrieval_latency_ms);
      }
      if (Array.isArray(data.sources) && data.sources.length > 0) {
        setActiveSourceKeys(
          data.sources.map((s: SourceCitation) => `${s.source}::${s.chunk_index}`)
        );
      }
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: 'bot',
          text: data.reply,
          latency_ms: data.retrieval_latency_ms,
          sources: data.sources,
        },
      ]);
    } catch {
      setBackendOnline(false);
      const cloudResult = await runBrowserFallbackSearch(queryText, graphData.nodes, groqKey);
      setLastLatency(cloudResult.retrieval_latency_ms);
      setActiveSourceKeys(
        cloudResult.sources.map((s) => `${s.source}::${s.chunk_index}`)
      );
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: 'bot',
          text: cloudResult.reply,
          latency_ms: cloudResult.retrieval_latency_ms,
          sources: cloudResult.sources,
        },
      ]);
    } finally {
      setIsTyping(false);
    }
  };

  const handleDeleteFile = async (filename: string) => {
    try {
      const res = await fetch(`${apiUrl}/documents/${encodeURIComponent(filename)}`, {
        method: 'DELETE',
      });
      if (res.ok) {
        setFiles((prev) => prev.filter((f) => f.name !== filename));
        fetchBackendState();
        return;
      }
    } catch {
      // Browser-native removal
    }
    setFiles((prev) => prev.filter((f) => f.name !== filename));
    setGraphData((prev) => {
      const nodeSourceById = new Map<string, string>();
      prev.nodes.forEach((n) => nodeSourceById.set(n.id, n.source));
      return {
        nodes: prev.nodes.filter((n) => n.source !== filename),
        links: prev.links.filter(
          (l) =>
            nodeSourceById.get(l.source) !== filename &&
            nodeSourceById.get(l.target) !== filename
        ),
      };
    });
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;
    const file = e.target.files[0];

    setIsUploading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${apiUrl}/upload`, {
        method: 'POST',
        body: formData,
      });
      if (res.ok) {
        setBackendOnline(true);
        const data = await res.json();
        if (typeof data.embed_latency_ms === 'number') {
          setLastLatency(data.embed_latency_ms);
        }
        await fetchBackendState();
        setIsUploading(false);
        e.target.value = '';
        return;
      }
    } catch {
      setBackendOnline(false);
    }

    // Real client-side PDF/MD/TXT text extraction via pdfjs-dist
    try {
      const t0 = performance.now();
      const extractedText = await extractReadableTextFromFile(file);
      const chunks = chunkCleanText(
        extractedText || `Document ${file.name} uploaded (no selectable text layer found in scanned PDF).`
      );
      const wasTruncated = chunks.length > MAX_BROWSER_CHUNKS;
      const cappedChunks = chunks.slice(0, MAX_BROWSER_CHUNKS);
      const hubId = `doc::${file.name}`;

      const docOffset = files.filter((f) => f.name !== file.name).length;
      const hubAngle = docOffset * 1.4;
      const hubX = docOffset === 0 ? 0 : Number((Math.cos(hubAngle) * 18).toFixed(2));
      const hubZ = docOffset === 0 ? 0 : Number((Math.sin(hubAngle) * 18).toFixed(2));

      const newNodes: GraphNode[] = [
        {
          id: hubId,
          label: file.name,
          type: 'document',
          source: file.name,
          preview: `Uploaded Document Hub: ${file.name} (${cappedChunks.length} extracted text chunks)`,
          x: hubX,
          y: 0,
          z: hubZ,
        },
        ...cappedChunks.map((c, idx) => ({
          id: `${file.name}_chunk_${idx}`,
          label: `${file.name} #${idx + 1}`,
          type: 'chunk' as const,
          source: file.name,
          chunk_index: idx,
          preview: c.slice(0, 260),
          fullText: c,
          x: Number((hubX + Math.cos((idx / cappedChunks.length) * Math.PI * 2) * 8.5).toFixed(2)),
          y: Number((((idx % 3) - 1) * 3.2).toFixed(2)),
          z: Number((hubZ + Math.sin((idx / cappedChunks.length) * Math.PI * 2) * 8.5).toFixed(2)),
        })),
      ];
      const newLinks: GraphLink[] = cappedChunks.map((_, idx) => ({
        source: hubId,
        target: `${file.name}_chunk_${idx}`,
        strength: 0.9,
      }));

      setGraphData((prev) => {
        const nodeSourceById = new Map<string, string>();
        prev.nodes.forEach((n) => nodeSourceById.set(n.id, n.source));
        const keptNodes = prev.nodes.filter((n) => n.source !== file.name);
        const keptLinks = prev.links.filter(
          (l) =>
            nodeSourceById.get(l.source) !== file.name &&
            nodeSourceById.get(l.target) !== file.name
        );
        return {
          nodes: [...keptNodes, ...newNodes],
          links: [...keptLinks, ...newLinks],
        };
      });
      setFiles((prev) => [
        ...prev.filter((f) => f.name !== file.name),
        {
          name: file.name,
          size: `${Math.max(0.5, Number((file.size / 1024).toFixed(1)))} KB (${cappedChunks.length} chunks)`,
          chunks: cappedChunks.length,
        },
      ]);
      setLastLatency(Number((performance.now() - t0).toFixed(2)));
      const truncNotice = wasTruncated
        ? ` (capped at ${MAX_BROWSER_CHUNKS} of ${chunks.length} chunks in browser fallback mode; run local FastAPI for full indexing)`
        : '';
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now(),
          role: 'bot',
          text: `Parsed **${file.name}** with PDF.js into **${cappedChunks.length} chunks**${truncNotice} and updated the 3D Knowledge Graph.`,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now(),
          role: 'bot',
          text: `⚠️ Could not parse **${file.name}**: ${err instanceof Error ? err.message : 'Unknown error'}`,
        },
      ]);
    } finally {
      setIsUploading(false);
      e.target.value = '';
    }
  };

  const handleFreshDemo = async () => {
    const welcome: ChatMessage[] = [
      {
        id: Date.now(),
        role: 'bot',
        text: 'Hello! I am your **Second Brain**. Upload any `.pdf`, `.md`, or `.txt` document in the sidebar, explore the **3D Knowledge Graph**, and ask me anything!',
      },
    ];
    setMessages(welcome);
    setActiveSourceKeys([]);
    setLastLatency(null);
    setActiveTab('split');
    localStorage.setItem('sb_messages', JSON.stringify(welcome));
    await fetchBackendState();
  };

  const handleSaveKey = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = keyDraft.trim();
    localStorage.setItem('sb_groq_key', cleaned);
    setGroqKey(cleaned);
    setShowKeyModal(false);
  };

  return (
    <div className="flex flex-col h-screen max-h-screen relative overflow-hidden bg-[#090814] font-sans">
      {/* Background blobs */}
      <div className="pointer-events-none absolute -top-[10%] -left-[10%] w-[50vw] h-[50vw] rounded-full mix-blend-screen filter blur-[120px] opacity-40 bg-[radial-gradient(circle,_#8a2be2_0%,_transparent_70%)] z-0"></div>
      <div className="pointer-events-none absolute -bottom-[10%] -right-[10%] w-[40vw] h-[40vw] rounded-full mix-blend-screen filter blur-[120px] opacity-40 bg-[radial-gradient(circle,_#4169e1_0%,_transparent_70%)] z-0"></div>

      {/* Groq Key Modal for Cloud/GitHub Pages Mode */}
      {showKeyModal && (
        <div className="fixed inset-0 bg-black/75 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <form
            onSubmit={handleSaveKey}
            className="glass-panel max-w-md w-full p-6 flex flex-col gap-4 border border-purple-500/40"
          >
            <div className="flex items-center gap-2 text-lg font-semibold text-white">
              <KeyRound size={20} className="text-purple-400" />
              Connect Groq API Key (Saved Privately in Browser)
            </div>
            <p className="text-xs text-gray-300 leading-relaxed">
              This saves your Groq key strictly in your browser&apos;s local storage so launching from the{' '}
              <b>GitHub Purple Button</b> runs live AI synthesis 24/7 even when your local Python server is off.
            </p>
            <input
              type="password"
              value={keyDraft}
              onChange={(e) => setKeyDraft(e.target.value)}
              placeholder="gsk_..."
              className="px-4 py-3 rounded-xl bg-black/50 border border-white/15 text-white text-sm outline-none focus:border-purple-400"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowKeyModal(false)}
                className="px-4 py-2 rounded-xl bg-white/10 text-gray-300 text-xs font-medium cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-xl bg-gradient-to-r from-[#8a2be2] to-[#4169e1] text-white text-xs font-semibold cursor-pointer"
              >
                Save Key
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Header */}
      <header className="shrink-0 glass-panel mx-5 mt-4 mb-3 px-6 py-3.5 flex flex-wrap justify-between items-center gap-4 z-10 relative">
        <div className="flex items-center gap-3">
          <BrainCircuit size={32} className="text-[#8a2be2]" />
          <div>
            <h1 className="text-gradient text-2xl font-semibold tracking-tight">Second Brain</h1>
            <p className="text-xs text-gray-400">
              {backendOnline
                ? 'FastAPI + ChromaDB Cosine Search • Groq LLM RAG • Three.js Graph'
                : 'Browser TF-IDF Fallback • PDF.js • Three.js 3D Knowledge Graph'}
            </p>
          </div>
        </div>

        {/* Center View Switcher */}
        <div className="flex items-center gap-2 bg-black/30 p-1.5 rounded-xl border border-white/10">
          <button
            onClick={() => setActiveTab('split')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'split'
                ? 'bg-gradient-to-r from-[#8a2be2] to-[#4169e1] text-white shadow'
                : 'text-gray-400 hover:text-white'
            }`}
          >
            <Network size={16} />
            3D Graph + Chat (Split)
          </button>
          <button
            onClick={() => setActiveTab('graph')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'graph'
                ? 'bg-gradient-to-r from-[#8a2be2] to-[#4169e1] text-white shadow'
                : 'text-gray-400 hover:text-white'
            }`}
          >
            <Network size={16} />
            3D Fullscreen
          </button>
          <button
            onClick={() => setActiveTab('chat')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'chat'
                ? 'bg-gradient-to-r from-[#8a2be2] to-[#4169e1] text-white shadow'
                : 'text-gray-400 hover:text-white'
            }`}
          >
            <MessageSquare size={16} />
            Chat Only
          </button>
        </div>

        <div className="flex items-center gap-2.5">
          {backendOnline ? (
            <div className="flex items-center gap-1.5 bg-emerald-500/15 border border-emerald-500/40 text-emerald-300 px-3 py-1.5 rounded-xl text-xs font-medium">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              FastAPI + ChromaDB {lastLatency !== null ? `(${lastLatency} ms)` : 'Live'}
            </div>
          ) : groqKey ? (
            <button
              onClick={() => {
                setKeyDraft(groqKey);
                setShowKeyModal(true);
              }}
              className="flex items-center gap-1.5 bg-emerald-500/15 border border-emerald-500/40 text-emerald-300 px-3 py-1.5 rounded-xl text-xs font-medium cursor-pointer"
              title="Browser TF-IDF + Groq API active. Click to update key."
            >
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              Browser TF-IDF + Groq {lastLatency !== null ? `(${lastLatency} ms)` : 'Active'}
            </button>
          ) : (
            <>
              <button
                onClick={() => {
                  setKeyDraft(groqKey);
                  setShowKeyModal(true);
                }}
                className="flex items-center gap-1.5 bg-purple-500/25 hover:bg-purple-500/35 border border-purple-400/50 text-purple-100 px-3 py-1.5 rounded-xl text-xs font-semibold transition-colors cursor-pointer"
              >
                <KeyRound size={14} className="text-purple-300" />
                Set Groq Key
              </button>
              <span
                className="flex items-center gap-1.5 bg-amber-500/15 border border-amber-400/40 text-amber-200 px-3 py-1.5 rounded-xl text-xs font-medium"
                title="Local FastAPI backend offline — using in-browser TF-IDF search. Run start_demo.bat locally for ChromaDB semantic embeddings."
              >
                <Zap size={14} className="text-amber-300" />
                Browser Mode {lastLatency !== null ? `(${lastLatency} ms)` : ''}
              </span>
            </>
          )}

          <motion.button
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            onClick={handleFreshDemo}
            title="Reset chat and refresh 3D Knowledge Graph for a clean live demo"
            className="flex items-center gap-2 bg-purple-500/20 border border-purple-400/40 text-purple-200 px-3 py-2 rounded-xl hover:bg-purple-500/30 transition-colors text-xs font-medium cursor-pointer"
          >
            <RotateCcw size={15} />
            Fresh Demo
          </motion.button>

          <a
            href="https://github.com/Arnav-102/SecondBrain"
            target="_blank"
            rel="noreferrer"
            className="no-underline"
          >
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              className="flex items-center gap-2 bg-white/10 border border-white/10 text-white px-3.5 py-2 rounded-xl hover:bg-white/20 transition-colors text-xs font-medium cursor-pointer"
            >
              <Code size={16} />
              GitHub
            </motion.button>
          </a>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 min-h-0 flex gap-5 px-5 pb-4 z-10 relative overflow-hidden">
        {/* Left Sidebar: Knowledge Base */}
        <aside className="glass-panel w-72 h-full min-h-0 shrink-0 flex flex-col p-5">
          <div className="shrink-0 flex items-center justify-between mb-4">
            <h2 className="text-xl font-medium">Knowledge Base</h2>
            <span className="text-xs bg-white/10 px-2.5 py-1 rounded-full text-gray-300">
              {files.length} docs
            </span>
          </div>

          <div className="flex-1 min-h-0 overflow-y-auto flex flex-col gap-3 pr-2 custom-scrollbar">
            <AnimatePresence>
              {files.length === 0 ? (
                <div className="text-xs text-gray-400 text-center py-8 border border-dashed border-white/10 rounded-xl p-4">
                  Upload any <b>.pdf</b>, <b>.md</b>, or <b>.txt</b> file to chunk, embed, and visualize in 3D.
                </div>
              ) : (
                files.map((f, i) => (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: i * 0.05 }}
                    key={f.name}
                    className="flex items-center gap-3 p-3 bg-white/5 rounded-xl border border-white/5"
                  >
                    <FileText size={24} className="text-[#4169e1] shrink-0" />
                    <div className="flex flex-col flex-1 overflow-hidden">
                      <span className="text-sm text-white font-medium truncate">{f.name}</span>
                      <span className="text-xs text-gray-400">{f.size}</span>
                    </div>
                    <button
                      onClick={() => handleDeleteFile(f.name)}
                      className="p-2 text-gray-400 hover:text-red-400 transition-colors bg-white/5 rounded-lg hover:bg-red-400/20 cursor-pointer"
                      title="Delete document"
                    >
                      <Trash2 size={16} />
                    </button>
                  </motion.div>
                ))
              )}
            </AnimatePresence>
          </div>

          <div className="mt-5">
            <input
              type="file"
              id="file-upload"
              className="hidden"
              onChange={handleFileUpload}
              accept=".pdf,.txt,.md"
            />
            <motion.label
              htmlFor="file-upload"
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.98 }}
              className="flex items-center justify-center gap-2 bg-gradient-to-r from-[#8a2be2] to-[#4169e1] text-white p-3 rounded-xl cursor-pointer font-medium w-full shadow-lg hover:shadow-xl transition-shadow"
            >
              {isUploading ? <Loader2 className="animate-spin" size={20} /> : <Upload size={20} />}
              {isUploading ? 'Parsing & Embedding...' : 'Upload PDF / MD / TXT'}
            </motion.label>
          </div>
        </aside>

        {/* Right Area: 3D Knowledge Graph + RAG Chat */}
        {(activeTab === 'split' || activeTab === 'graph') && (
          <section className="glass-panel flex-1 h-full min-h-0 flex flex-col p-3 relative overflow-hidden">
            <KnowledgeGraph3D
              nodes={graphData.nodes}
              links={graphData.links}
              activeSourceKeys={activeSourceKeys}
              backendOnline={backendOnline}
            />
          </section>
        )}

        {(activeTab === 'split' || activeTab === 'chat') && (
          <section className="glass-panel flex-1 h-full min-h-0 flex flex-col p-5 relative overflow-hidden">
            {/* Messages */}
            <div
              ref={chatContainerRef}
              className="flex-1 min-h-0 overflow-y-auto flex flex-col gap-5 pr-3 custom-scrollbar"
            >
              {messages.map((msg) => (
                <motion.div
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  key={msg.id}
                  className={`flex gap-4 ${msg.role === 'user' ? 'flex-row-reverse' : 'flex-row'}`}
                >
                  <div
                    className={`w-10 h-10 rounded-full flex items-center justify-center shrink-0 ${
                      msg.role === 'user' ? 'bg-white/10' : 'bg-[#8a2be2]'
                    }`}
                  >
                    {msg.role === 'user' ? <User size={20} /> : <Bot size={20} />}
                  </div>
                  <div
                    className={`p-4 max-w-[85%] border ${
                      msg.role === 'user'
                        ? 'bg-white/5 border-white/5 rounded-2xl rounded-tr-none'
                        : 'bg-[#8a2be2]/10 border-[#8a2be2]/20 rounded-2xl rounded-tl-none'
                    }`}
                  >
                    <div className="prose prose-invert prose-p:leading-relaxed prose-pre:bg-black/40 prose-pre:border prose-pre:border-white/10 max-w-none text-[15px]">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.text}</ReactMarkdown>
                    </div>

                    {/* Retrieval Metadata & Citations Footer */}
                    {msg.role === 'bot' && (msg.latency_ms !== undefined || (msg.sources && msg.sources.length > 0)) && (
                      <div className="mt-3 pt-3 border-t border-white/10 flex flex-col gap-2">
                        <div className="flex items-center gap-3 text-xs text-gray-400">
                          {msg.latency_ms !== undefined && (
                            <span className="flex items-center gap-1 text-emerald-400 font-mono">
                              <Zap size={12} /> {msg.latency_ms} ms retrieval
                            </span>
                          )}
                          {msg.sources && msg.sources.length > 0 && (
                            <span className="flex items-center gap-1 text-purple-300">
                              <BookOpen size={12} /> {msg.sources.length} context chunks cited
                            </span>
                          )}
                        </div>

                        {msg.sources && msg.sources.length > 0 && (
                          <div className="flex flex-wrap gap-1.5 mt-1">
                            {msg.sources.map((src, idx) => (
                              <button
                                key={idx}
                                type="button"
                                onClick={() =>
                                  setActiveSourceKeys([`${src.source}::${src.chunk_index}`])
                                }
                                title={`${src.snippet} (Click to highlight in 3D Graph)`}
                                className="text-[11px] bg-black/40 hover:bg-purple-500/30 border border-white/10 hover:border-purple-400/50 px-2.5 py-1 rounded-lg text-gray-200 transition-colors cursor-pointer"
                              >
                                🎯 {src.source} #chunk-{src.chunk_index + 1} ({src.similarity}%)
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </motion.div>
              ))}
              {isTyping && (
                <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex gap-4">
                  <div className="w-10 h-10 rounded-full flex items-center justify-center bg-[#8a2be2]">
                    <Bot size={20} />
                  </div>
                  <div className="p-4 flex items-center gap-1.5">
                    <motion.div
                      animate={{ y: [0, -5, 0] }}
                      transition={{ repeat: Infinity, duration: 0.6, delay: 0 }}
                      className="w-1.5 h-1.5 bg-gray-400 rounded-full"
                    />
                    <motion.div
                      animate={{ y: [0, -5, 0] }}
                      transition={{ repeat: Infinity, duration: 0.6, delay: 0.2 }}
                      className="w-1.5 h-1.5 bg-gray-400 rounded-full"
                    />
                    <motion.div
                      animate={{ y: [0, -5, 0] }}
                      transition={{ repeat: Infinity, duration: 0.6, delay: 0.4 }}
                      className="w-1.5 h-1.5 bg-gray-400 rounded-full"
                    />
                  </div>
                </motion.div>
              )}
            </div>

            {/* Input Area */}
            <form onSubmit={handleSend} className="shrink-0 mt-4 flex gap-3">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask anything about your uploaded documents..."
                className="flex-1 px-5 py-4 rounded-xl bg-black/20 border border-white/10 text-white font-sans text-base outline-none focus:border-[#8a2be2]/50 transition-colors"
              />
              <motion.button
                type="submit"
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
                disabled={isTyping}
                className={`px-6 rounded-xl bg-gradient-to-r from-[#8a2be2] to-[#4169e1] text-white flex items-center justify-center cursor-pointer ${
                  isTyping ? 'opacity-70' : 'opacity-100'
                } shadow-lg hover:shadow-xl transition-shadow`}
              >
                <Send size={20} />
              </motion.button>
            </form>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
