const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

// Desktop launches often omit ~/.local/bin from PATH.
function toolPath(tool, configured, folders, env = process.env, home = os.homedir()) {
  if (configured) return configured;
  const name = process.platform === 'win32' ? tool + '.exe' : tool;
  const candidates = [
    ...folders.map(folder => tool === 'ent' ? path.join(folder, 'tools') : path.join(folder, 'build', 'bin')),
    ...(env.PATH || '').split(path.delimiter).filter(dir => path.isAbsolute(dir)),
    path.join(home, '.local', 'bin'),
    path.join(home, '.local', 'share', 'ent-lang', 'current', 'bin'),
  ];
  for (const dir of candidates) {
    const file = path.join(dir, name);
    try {
      fs.accessSync(file, fs.constants.X_OK);
      if (fs.statSync(file).isFile()) return file;
    } catch { /* Continue with the next installation. */ }
  }
}

module.exports = { serverPath: toolPath.bind(null, 'ent-lsp'), driverPath: toolPath.bind(null, 'ent') };
