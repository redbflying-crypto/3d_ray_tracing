// Runs one Python lab inside Pyodide (CPython compiled to WebAssembly), off the page's main thread.
// Messages out: {k:'status',s} {k:'out',s} {k:'img',name,bytes} {k:'done'} {k:'error',s}
const BASE = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
const DIR = '/home/pyodide/labs';
const CODE = [
  'import sys, importlib, os',
  "sys.path.insert(0, '/home/pyodide/labs')",
  "os.chdir('/home/pyodide')",
  "for _k in [k for k in sys.modules if k == 'rtlab' or k.startswith('lab')]:",
  '    del sys.modules[_k]',
  'import rtlab',
  'importlib.import_module(MOD).main()',
  '_ok = sum(r for r, _ in rtlab.RESULTS)',
  "print(f'\\n{_ok}/{len(rtlab.RESULTS)} checks passed')",
].join('\n');
let py = null;

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (!py) {
      postMessage({ k: 'status', s: 'Downloading Python for the browser (about 12 MB, only the first time)…' });
      importScripts(BASE + 'pyodide.js');
      py = await loadPyodide({ indexURL: BASE });
      postMessage({ k: 'status', s: 'Loading NumPy and Pillow…' });
      await py.loadPackage(['numpy', 'pillow']);
      py.setStdout({ batched: (s) => postMessage({ k: 'out', s }) });
      py.setStderr({ batched: (s) => postMessage({ k: 'out', s }) });
    }
    py.FS.mkdirTree(DIR + '/out');
    for (const f of py.FS.readdir(DIR + '/out')) if (f.endsWith('.png')) py.FS.unlink(DIR + '/out/' + f);
    for (const [name, text] of Object.entries(m.files)) py.FS.writeFile(DIR + '/' + name, text);
    postMessage({ k: 'status', s: 'Running ' + m.mod + '.py…' });
    py.globals.set('MOD', m.mod);
    await py.runPythonAsync(CODE);
    for (const f of py.FS.readdir(DIR + '/out')) {
      if (!f.endsWith('.png')) continue;
      const bytes = py.FS.readFile(DIR + '/out/' + f);
      postMessage({ k: 'img', name: f, bytes }, [bytes.buffer]);
    }
    postMessage({ k: 'done' });
  } catch (err) {
    const msg = String((err && err.message) || err).trim().split('\n').slice(-8).join('\n');
    postMessage({ k: 'error', s: msg });
  }
};
