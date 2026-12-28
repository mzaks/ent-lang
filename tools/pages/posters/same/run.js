// Runs atoms.wasm (atoms.ent, built with ent build --web) once, away from
// the page's own thread, and hands on what it says.
self.Module = { print: line => postMessage(line), printErr: line => postMessage('! ' + line) }
importScripts('atoms.js')
