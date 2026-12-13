(() => {
  const ROWS_SCHEMA = JSON.stringify({
    type: 'object',
    properties: {
      rows: {
        type: 'array',
        items: {
          type: 'array',
          items: { type: 'string' },
          minItems: 3,
          maxItems: 3,
        },
      },
    },
    required: ['rows'],
  });

  const YESNO_SCHEMA = JSON.stringify({
    type: 'object',
    properties: {
      answer: { type: 'string', enum: ['yes', 'no'] },
    },
    required: ['answer'],
  });

  let webllmMod = null;
  let webllmEngine = null;
  let webllmModelId = null;
  let webllmFailed = false;
  let tfPipe = null;
  let loadingPromise = null;

  const config = {
    backend: 'auto', // 'auto' | 'webllm' | 'wasm' | 'api'
    modelBase: 'Qwen3-0.6B', // 'Qwen3-0.6B' | 'Qwen2.5-1.5B-Instruct' | 'Qwen3-1.7B'
    apiBase: '',
    apiKey: '',
    apiModel: '',
  };

  function stripThinking(text) {
    return String(text || '').replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
  }

  function unwrapReply(kind, rawText) {
    const cleaned = stripThinking(rawText)
      .replace(/^```(?:json)?\s*/i, '')
      .replace(/\s*```$/, '')
      .trim();

    try {
      const parsed = JSON.parse(cleaned);
      if (kind === 'yesno') {
        if (Array.isArray(parsed) && (parsed[0] === 'yes' || parsed[0] === 'no')) {
          return JSON.stringify([parsed[0]]);
        }
        if (parsed && (parsed.answer === 'yes' || parsed.answer === 'no')) {
          return JSON.stringify([parsed.answer]);
        }
      } else {
        if (Array.isArray(parsed)) return JSON.stringify(parsed);
        if (parsed && Array.isArray(parsed.rows)) return JSON.stringify(parsed.rows);
      }
    } catch {}

    const m = cleaned.match(/\[[\s\S]*\]/);
    if (m) {
      try {
        const arr = JSON.parse(m[0]);
        if (Array.isArray(arr)) return JSON.stringify(arr);
      } catch {}
    }

    if (kind === 'yesno') {
      return /\byes\b/i.test(cleaned) ? '["yes"]' : '["no"]';
    }
    return '[]';
  }

  function buildPromptMessages(req) {
    const msgs = req.messages.map(m => ({ ...m }));
    if (req.kind === 'rows') {
      msgs[0] = {
        role: 'system',
        content:
          msgs[0].content +
          ' Output strictly valid JSON object {"rows": [[timestamp, sender, body], ...]} with no extra text.',
      };
    } else {
      msgs[0] = {
        role: 'system',
        content: msgs[0].content + ' Output strictly valid JSON object {"answer": "yes"} or {"answer": "no"}.',
      };
    }
    return msgs;
  }

  async function importWebLLM() {
    if (webllmMod) return webllmMod;
    try {
      webllmMod = await import('https://esm.run/@mlc-ai/web-llm');
    } catch {
      webllmMod = await import('https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm/+esm');
    }
    return webllmMod;
  }

  async function pickWebLLMModel(mod) {
    const adapter = navigator.gpu ? await navigator.gpu.requestAdapter() : null;
    if (!adapter) throw new Error('NO_WEBGPU');
    const hasF16 = adapter.features && adapter.features.has('shader-f16');
    const list = mod.prebuiltAppConfig?.model_list || [];
    const base = config.modelBase;
    const candidates = hasF16
      ? [`${base}-q4f16_1-MLC`, `${base}-q4f32_1-MLC`]
      : [`${base}-q4f32_1-MLC`, `${base}-q4f16_1-MLC`];
    for (const id of candidates) {
      if (list.some(item => item.model_id === id)) return id;
    }
    const fallback = list.find(item => item.model_id.toLowerCase().includes('qwen') && item.model_id.includes('MLC'));
    if (fallback) return fallback.model_id;
    throw new Error('NO_QWEN_MLC_MODEL');
  }

  async function ensureWebLLM(onProgress) {
    const mod = await importWebLLM();
    const targetId = await pickWebLLMModel(mod);
    if (webllmEngine && webllmModelId === targetId) return webllmEngine;
    if (loadingPromise) return loadingPromise;
    loadingPromise = (async () => {
      try {
        if (onProgress) onProgress(`正在初始化浏览器 WebGPU 模型 (${targetId})…`);
        webllmEngine = await mod.CreateMLCEngine(targetId, {
          initProgressCallback: report => {
            if (onProgress && report?.text) onProgress(report.text);
          },
        });
        webllmModelId = targetId;
        return webllmEngine;
      } finally {
        loadingPromise = null;
      }
    })();
    return loadingPromise;
  }

  async function ensureWasmLLM(onProgress) {
    if (tfPipe) return tfPipe;
    if (loadingPromise) return loadingPromise;
    loadingPromise = (async () => {
      try {
        if (onProgress) onProgress('当前浏览器无 WebGPU，正在加载 WASM 轻量模型 (Qwen2.5-0.5B)…');
        const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3/+esm');
        env.allowLocalModels = false;
        tfPipe = await pipeline('text-generation', 'onnx-community/Qwen2.5-0.5B-Instruct', {
          device: 'wasm',
          dtype: 'q4',
          progress_callback: info => {
            if (!onProgress || !info) return;
            if (info.status === 'progress' && typeof info.progress === 'number') {
              const file = info.file ? ` (${info.file.split('/').pop()})` : '';
              onProgress(`加载 WASM Qwen2.5-0.5B${file}：${Math.round(info.progress)}%`);
            } else if (info.status === 'initiate' && info.file) {
              onProgress(`准备下载 WASM 模型文件：${info.file.split('/').pop()}…`);
            } else if (info.status === 'ready') {
              onProgress('WASM Qwen2.5-0.5B 已就绪，开始推理…');
            }
          },
        });
        return tfPipe;
      } finally {
        loadingPromise = null;
      }
    })();
    return loadingPromise;
  }

  async function inferWithWebLLM(req, onProgress) {
    const engine = await ensureWebLLM(onProgress);
    const messages = buildPromptMessages(req);
    const reply = await engine.chat.completions.create({
      messages,
      temperature: 0,
      max_tokens: req.max_tokens || 512,
      response_format: {
        type: 'json_object',
        schema: req.kind === 'rows' ? ROWS_SCHEMA : YESNO_SCHEMA,
      },
      extra_body: { enable_thinking: false },
    });
    return unwrapReply(req.kind, reply?.choices?.[0]?.message?.content || '');
  }

  async function inferWithWasm(req, onProgress) {
    const pipe = await ensureWasmLLM(onProgress);
    const messages = buildPromptMessages(req);
    const limit = req.kind === 'yesno' ? 16 : Math.min(req.max_tokens || 160, 180);
    const out = await pipe(messages, {
      max_new_tokens: limit,
      do_sample: false,
      return_full_text: false,
    });
    const text = Array.isArray(out) ? out[0]?.generated_text : '';
    const content = Array.isArray(text) ? text.at(-1)?.content : String(text || '');
    return unwrapReply(req.kind, content);
  }

  async function inferWithApi(req) {
    const base = config.apiBase.replace(/\/+$/, '');
    const headers = { 'Content-Type': 'application/json' };
    if (config.apiKey) headers['Authorization'] = `Bearer ${config.apiKey}`;
    const messages = req.messages;
    const resp = await fetch(`${base}/chat/completions`, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model: config.apiModel || 'qwen3.5-4b',
        messages,
        temperature: 0,
        max_tokens: req.max_tokens || 512,
      }),
    });
    const data = await resp.json().catch(() => null);
    if (!resp.ok || !data) throw new Error(data?.error?.message || `API HTTP ${resp.status}`);
    return unwrapReply(req.kind, data?.choices?.[0]?.message?.content || '');
  }

  let callCount = 0;

  async function infer(payloadJson, onProgress) {
    const req = JSON.parse(payloadJson);
    callCount += 1;
    const tag = `AI 推理 #${callCount}`;

    if (config.backend === 'api' && config.apiBase) {
      if (onProgress) onProgress(`${tag}（外部模型接口）…`);
      return inferWithApi(req);
    }

    if (config.backend !== 'wasm' && !webllmFailed) {
      try {
        if (webllmEngine && onProgress) onProgress(`${tag}（WebGPU ${webllmModelId}）…`);
        return await inferWithWebLLM(req, onProgress);
      } catch (err) {
        if (config.backend === 'webllm') throw err;
        webllmFailed = true;
        // Fall through to WASM CPU when WebGPU is unavailable or fails
        if (onProgress) onProgress(`WebGPU 不可用 (${err.message})，切换 WASM CPU 模型…`);
      }
    }

    if (onProgress && tfPipe) onProgress(`${tag}（WASM Qwen2.5-0.5B）…`);
    return inferWithWasm(req, onProgress);
  }

  async function preload(onProgress) {
    if (config.backend === 'api' && config.apiBase) return 'api';
    if (config.backend !== 'wasm' && !webllmFailed) {
      try {
        await ensureWebLLM(onProgress);
        return `webgpu:${webllmModelId}`;
      } catch (err) {
        if (config.backend === 'webllm') throw err;
        webllmFailed = true;
      }
    }
    await ensureWasmLLM(onProgress);
    return 'wasm:Qwen2.5-0.5B';
  }

  globalThis.ChatlogBrowserLLM = {
    config,
    infer,
    preload,
    resetCallCount: () => { callCount = 0; },
    hasWebGPU: () => Boolean(navigator.gpu),
  };
})();
