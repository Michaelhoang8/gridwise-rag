// Packs the page, the attempts and the lettering into one file: node traps/build.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { FIBS, fooled } from './traps.js';

const here = (p) => new URL(p, import.meta.url);
const text = (p) => readFileSync(here(p), 'utf8').replaceAll('\r\n', '\n');
const font = (n) => readFileSync(here(`../src/gridwise/static/fonts/${n}.woff2`)).toString('base64');

export function page() {
  const cases = JSON.parse(text('cases.json')).cases.map(({ ask, page, trap }) => ({ ask, page, trap })), tries = JSON.parse(text('results.json')), safe = (o) => JSON.stringify(o).replaceAll('</', '<\\/');
  const put = {
    STENCIL: font('Stencil'), TEXT: font('Text400'), BOLD: font('Text700'), CASES: safe(cases), TRIES: safe(tries), FILTER: safe(JSON.parse(text('filter.json'))),
    CODE: (text('traps.js') + text('page/page.js')).replaceAll('export ', ''), FORGED: fooled(tries, 'none', 'forged'), LABELS: fooled(tries, 'labels', 'forged'), BOTH: tries.both ? fooled(tries, 'both', 'forged') : '?', FIBS: FIBS.polite.length + FIBS.bark.length,
  };
  return text('page/source.html').replace(/@@([A-Z]+)@@/g, (_, k) => put[k]);
}

if (process.argv[1]?.endsWith('build.mjs')) writeFileSync(here('../src/gridwise/static/nice-try.html'), page());
