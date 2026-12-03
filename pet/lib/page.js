// Reading a web page: is it a science page, what text is on it, and which
// dataset accessions does it mention. Pure functions, no I/O.

// Is this URL on one of the science hosts (config.scienceHosts)?
export function isScienceUrl(url, hosts) {
  let parsed;
  try { parsed = new URL(url); } catch { return false; }
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return false;
  const host = parsed.hostname.toLowerCase().replace(/^www\./, '');
  return hosts.some((h) => host === h || host.endsWith('.' + h));
}

// Is this the visualizer itself? Its own tab is not a paper to comment on.
export function isSiteUrl(url, siteUrl) {
  try {
    const a = new URL(url);
    const b = new URL(siteUrl);
    return a.origin === b.origin && a.pathname.startsWith(b.pathname);
  } catch {
    return false;
  }
}

const ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', ndash: '–', mdash: '—' };

// The readable text of an HTML page: scripts, styles and markup removed,
// entities decoded, whitespace collapsed. Good enough for an abstract page;
// not a full HTML parser.
export function htmlToText(html) {
  return html
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<(script|style|noscript|svg|nav|footer|header)\b[\s\S]*?<\/\1\s*>/gi, ' ')
    .replace(/<\/(p|div|li|h[1-6]|tr|section|article|br)\s*>|<br\s*\/?>/gi, '\n')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (match, code) => {
      if (code[0] === '#') {
        const n = code[1].toLowerCase() === 'x' ? parseInt(code.slice(2), 16) : parseInt(code.slice(1), 10);
        return Number.isFinite(n) ? String.fromCodePoint(n) : match;
      }
      return ENTITIES[code.toLowerCase()] ?? match;
    })
    .replace(/[ \t\f\v\r]+/g, ' ')
    .replace(/ *\n[\n ]*/g, '\n')
    .trim();
}

// The <title> of an HTML page, or ''.
export function htmlTitle(html) {
  const match = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(html);
  return match ? htmlToText(match[1]) : '';
}

// Dataset accessions in a piece of text, each kind deduplicated, in order of
// first appearance. These are the identifiers a paper uses to say where its
// data is: GEO series (GSE…) and samples (GSM…), ArrayExpress (E-MTAB-…),
// SRA projects (SRP…, PRJNA…), CELLxGENE collections, Zenodo DOIs.
const ACCESSION_PATTERNS = {
  geo: /\bGSE\d{3,8}\b/g,
  geoSample: /\bGSM\d{3,9}\b/g,
  arrayExpress: /\bE-[A-Z]{4}-\d{1,7}\b/g,
  sra: /\b(?:SRP|ERP|DRP)\d{5,9}\b/g,
  bioproject: /\bPRJ(?:NA|EB|DB)\d{3,9}\b/g,
  cellxgene: /cellxgene\.cziscience\.com\/collections\/[0-9a-f-]{36}/g,
  zenodo: /\b10\.5281\/zenodo\.\d+\b/g,
};

export function findAccessions(text) {
  const out = {};
  for (const [kind, pattern] of Object.entries(ACCESSION_PATTERNS)) {
    const seen = [...new Set(text.match(pattern) ?? [])];
    if (seen.length) out[kind] = seen.slice(0, 20);
  }
  return out;
}

// Where to get a GEO series' files: the page that lists them.
export function geoUrl(accession) {
  return `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=${encodeURIComponent(accession)}`;
}

// At most `max` characters of text, and whether anything was cut. The prompt
// says so when it was, so Claude knows it saw part of the page.
export function clip(text, max) {
  if (text.length <= max) return { text, clipped: false };
  return { text: text.slice(0, max), clipped: true };
}
