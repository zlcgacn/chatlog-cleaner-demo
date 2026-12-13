(() => {
  const PYODIDE_INDEX = 'https://cdn.jsdelivr.net/pyodide/v0.27.5/full/';
  const PY_FILES = [
    'chatlog_cleaner/__init__.py',
    'chatlog_cleaner/core.py',
    'chatlog_cleaner/_layout.py',
    'chatlog_cleaner/_models.py',
    'chatlog_cleaner/_ai.py',
    'demo_runner.py',
  ];

  let pyodide = null;
  let bootPromise = null;
  const blobUrls = new Map();

  async function boot(onStatus) {
    if (pyodide) return pyodide;
    if (bootPromise) return bootPromise;
    bootPromise = (async () => {
      try {
        if (onStatus) onStatus('loading_pyodide');
        if (typeof globalThis.loadPyodide !== 'function') {
          await new Promise((resolve, reject) => {
            const script = document.createElement('script');
            script.src = `${PYODIDE_INDEX}pyodide.js`;
            script.onload = resolve;
            script.onerror = () => reject(new Error('Pyodide CDN 加载失败，请检查网络连接。'));
            document.head.appendChild(script);
          });
        }
        const instance = await globalThis.loadPyodide({ indexURL: PYODIDE_INDEX });
        if (onStatus) onStatus('mounting_code');
        instance.FS.mkdirTree('/app/chatlog_cleaner');
        await Promise.all(
          PY_FILES.map(async (relPath) => {
            const resp = await fetch(`./${relPath}?manual=1`);
            if (!resp.ok) throw new Error(`加载模块失败: ${relPath} (HTTP ${resp.status})`);
            const text = await resp.text();
            instance.FS.writeFile(`/app/${relPath}`, text, { encoding: 'utf8' });
          })
        );
        await instance.runPythonAsync(`
import sys
if '/app' not in sys.path:
    sys.path.insert(0, '/app')
import demo_runner
`);
        pyodide = instance;
        if (onStatus) onStatus('ready');
        return pyodide;
      } catch (err) {
        bootPromise = null;
        throw err;
      }
    })();
    return bootPromise;
  }

  async function callRunner(fnName, ...args) {
    const rt = await boot();
    const mod = rt.globals.get('demo_runner');
    const fn = mod[fnName];
    try {
      const rawJson = fn(...args);
      return JSON.parse(rawJson);
    } finally {
      if (fn && typeof fn.destroy === 'function') fn.destroy();
      if (mod && typeof mod.destroy === 'function') mod.destroy();
    }
  }

  function makeDownloadUrl(key, content, mime = 'application/json;charset=utf-8') {
    const prev = blobUrls.get(key);
    if (prev) URL.revokeObjectURL(prev);
    const url = URL.createObjectURL(new Blob([content], { type: mime }));
    blobUrls.set(key, url);
    return url;
  }

  globalThis.ChatlogBridge = {
    boot,
    loadBytes: async (uint8Array) => {
      const rt = await boot();
      rt.FS.writeFile('/tmp/upload_input.bin', uint8Array);
      return callRunner('run_load_file', '/tmp/upload_input.bin');
    },
    parseLines: async (linesJson, mode, onAiProgress) => {
      if (mode === 'normalized' || !globalThis.ChatlogBrowserLLM) {
        return callRunner('run_parse', linesJson, mode);
      }
      const rt = await boot();
      const mod = rt.globals.get('demo_runner');
      const fn = mod.run_parse_async;
      globalThis.ChatlogBrowserLLM.resetCallCount();
      const jsInfer = payloadJson => globalThis.ChatlogBrowserLLM.infer(payloadJson, onAiProgress);
      try {
        const rawJson = await fn(linesJson, mode, jsInfer);
        return JSON.parse(rawJson);
      } finally {
        if (fn && typeof fn.destroy === 'function') fn.destroy();
        if (mod && typeof mod.destroy === 'function') mod.destroy();
      }
    },
    normalize: input => callRunner('run_normalize', input),
    sort: input => callRunner('run_sort', input),
    system: input => callRunner('run_system', input),
    mask: input => callRunner('run_mask', input),
    getSources: () => callRunner('get_sources'),
    makeDownloadUrl,
  };
})();
