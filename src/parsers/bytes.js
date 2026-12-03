// Reading a visitor's file as a stream of bytes, and cutting that stream into
// lines, without ever holding the whole file as one string.
//
// Why bytes and not text: a 10x matrix can be a few hundred megabytes of
// digits. Turning it into JavaScript strings (two bytes per character, one
// small object per line) would cost several times the file's size and most of
// the parsing time. The parsers in this folder therefore read numbers straight
// out of the Uint8Array chunks the browser hands over, and only make strings
// for the few things that are text (names, labels).
//
// Everything here uses browser built-ins that Node has too (Blob.stream(),
// DecompressionStream, TextDecoder), so it is tested in Node
// (test/parsers.test.js) with Blobs made from the files in test/fixtures/.
// Nothing touches the DOM, and no byte leaves the browser tab.

/**********************************************
 *                  Limits                    *
 **********************************************/

// How much input the page takes. Named here so that the messages, the upload
// panel and the tests all use the same numbers.
export const WARN_BYTES = 500 * 1024 * 1024;        // above this the page warns that loading will take a while
export const MAX_BYTES = 2 * 1024 * 1024 * 1024;    // above this it refuses: a browser tab cannot be trusted with more
export const MAX_GENES = 40000;                     // more rows than any single-species 10x reference has
export const MAX_CELLS = 200000;                    // cells declared in a file's header (kept: at most 5,000 of them)

const NEWLINE = 10;         // \n
const RETURN = 13;          // \r
const QUOTE = 34;           // "

/**********************************************
 *                  Errors                    *
 **********************************************/

// ParseError
// What it is for: every problem a parser finds in a visitor's file. The
//   message is written for that visitor: it names the file, the line when
//   there is one, what is wrong, and what to do about it.
// Fields: file (name), line (1-based, or null), problem, fix: the parts the
//   message is made of, so the page can show them separately if it wants to.
export class ParseError extends Error {
  constructor(file, line, problem, fix) {
    super(`${file}${line === null ? '' : `, line ${line.toLocaleString('en-US')}`}: ${problem} ${fix}`);
    this.name = 'ParseError';
    this.file = file;
    this.line = line;
    this.problem = problem;
    this.fix = fix;
  }
}

// checkSize(file)
// What it is for: refuses a file that is too large before a single byte of it
//   is read.
// Input:  file = a Blob or File.
// Output: nothing. Throws a ParseError above MAX_BYTES.
export function checkSize(file) {
  if (file.size > MAX_BYTES) {
    throw new ParseError(nameOf(file), null,
      `the file is ${megabytes(file.size)}, more than the ${megabytes(MAX_BYTES)} this page reads.`,
      'Cut it down first, for example to a few thousand cells, and upload that.');
  }
}

// A file's name for messages. A bare Blob (the tests use them) has none.
export function nameOf(file) {
  return (file && file.name) || 'the file';
}

// "512 MB", "2.0 GB".
export function megabytes(bytes) {
  const mb = bytes / (1024 * 1024);
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb).toLocaleString('en-US')} MB`;
}


/**********************************************
 *              Reading bytes                 *
 **********************************************/

// isGzip(file)
// What it is for: tells whether a file is gzip-compressed, by its first two
//   bytes. Every gzip file starts with the bytes 1f 8b (RFC 1952, section
//   2.3.1), and no text file does. The name is not trusted: a file called
//   .gz that a browser or a server has already unpacked is plain text.
// Input:  file = a Blob or File.
// Output: a promise of true or false.
// Cost:   reads at most 2 bytes.
export async function isGzip(file) {
  if (file.size < 2) return false;
  const head = new Uint8Array(await file.slice(0, 2).arrayBuffer());
  return head[0] === 0x1f && head[1] === 0x8b;
}

// openText(file)
// What it is for: the first step of every parser: a file's content as a
//   stream of bytes, whether or not the file is compressed. If its first
//   two bytes are 1f 8b (see isGzip; the name is not trusted), the bytes are
//   piped through the browser's own gzip decompressor,
//   DecompressionStream('gzip'), so that what comes out is the text inside.
// Input:  file = a Blob or File.
// Output: a promise of { stream, gzip, fileBytes }
//         stream    = ReadableStream of Uint8Array chunks of the content;
//         gzip      = whether it is being decompressed;
//         fileBytes = function: how many bytes of the FILE have been read so
//                     far (compressed bytes for a .gz, which is what the
//                     file's size is measured in). Progress = this / file.size.
//         Throws a ParseError if the file is over MAX_BYTES.
// Cost:   reads at most 2 bytes itself; the stream reads the rest on demand.
export async function openText(file) {
  checkSize(file);
  const gzip = await isGzip(file);
  let read = 0;
  // A pass-through that counts the bytes on their way from the disk.
  const counter = new TransformStream({
    transform(chunk, controller) { read += chunk.byteLength; controller.enqueue(chunk); },
  });
  let stream = file.stream().pipeThrough(counter);
  if (gzip) stream = stream.pipeThrough(new DecompressionStream('gzip'));
  return { stream, gzip, fileBytes: () => read };
}

// readChunks(file, onChunk, { onProgress, signal })
// What it is for: hands a file to a parser piece by piece, decompressing on
//   the way if it is gzip (openText). The file is never in memory as a
//   whole: the browser reads it from disk in chunks (64 KB or so) and each
//   chunk can be freed as soon as the parser has looked at it.
// Input:  file     = a Blob or File.
//         onChunk  = function(bytes: Uint8Array). Called once per chunk of
//                    the (decompressed) content, in order. The array is only
//                    valid during the call: copy what must be kept. Return
//                    false to stop reading early.
//         onProgress(done, total) = optional; called after each chunk with
//                    the bytes of the FILE read so far (compressed bytes for
//                    a .gz, which is what its size is measured in) and its size.
//         signal   = optional AbortSignal; aborting it stops the reading and
//                    rejects with the signal's reason (an AbortError).
// Output: a promise that resolves when the file has been read (or the read
//   was stopped). Rejects with a ParseError if the gzip data is damaged or
//   cut short.
// Cost:   O(file size) time; memory of one chunk at a time.
export async function readChunks(file, onChunk, { onProgress = null, signal = null } = {}) {
  const name = nameOf(file);
  const { stream, gzip, fileBytes } = await openText(file);
  const reader = stream.getReader();
  try {
    for (;;) {
      if (signal && signal.aborted) throw signal.reason || new DOMException('The read was cancelled.', 'AbortError');
      const { done, value } = await reader.read();
      if (done) break;
      const goOn = onChunk(value);
      if (onProgress) onProgress(Math.min(fileBytes(), file.size), file.size);
      if (goOn === false) break;
    }
  } catch (error) {
    // The decompressor reports damaged or truncated data as a TypeError (the
    // Compression Streams standard says so); anything else is passed on as it is.
    if (gzip && error instanceof TypeError) {
      throw new ParseError(name, null,
        'the gzip data is damaged or ends early, so it could not be decompressed.',
        'The file was probably cut off while it was copied or downloaded: get it again.');
    }
    throw error;
  } finally {
    reader.cancel().catch(() => {});                  // stop the browser reading the rest; an error here changes nothing
  }
}

// readHead(file, bytes)
// What it is for: the first part of a file's content, decompressed if needed,
//   as one Uint8Array. The CSV sniffer looks at this and nothing else.
// Input:  bytes = how much to return at most. (Browsers hand a file over in
//   chunks of their own choosing, from a few kilobytes to the whole file at
//   once; whatever arrives beyond `bytes` is cut off, so the result does not
//   depend on that.)
// Output: a promise of { bytes: Uint8Array, complete: boolean }; complete is
//   true if that is the whole content of the file.
// Cost:   O(bytes) time and memory (plus the one chunk that crossed the line).
export async function readHead(file, bytes = 64 * 1024) {
  const parts = [];
  let total = 0;
  let ended = true;                                   // did the file end before `bytes` were reached?
  await readChunks(file, (chunk) => {
    parts.push(chunk.slice());
    total += chunk.byteLength;
    if (total > bytes) { ended = false; return false; }   // more than asked for exists: stop here
    return true;
  });
  const head = new Uint8Array(Math.min(total, bytes));
  let at = 0;
  for (const part of parts) {
    const room = head.length - at;
    head.set(room >= part.byteLength ? part : part.subarray(0, room), at);
    at += Math.min(room, part.byteLength);
  }
  return { bytes: head, complete: ended };
}


/**********************************************
 *                 Lines                      *
 **********************************************/

// createLineSplitter(onLine, { quoted })
// What it is for: cuts a stream of chunks into lines and hands each line to
//   a parser as a range of bytes. Handles the things that make this harder
//   than it sounds:
//     - \n and \r\n line ends (Unix and Windows), also mixed;
//     - a line that starts in one chunk and ends in the next (or spans
//       several): its pieces are joined in a small buffer of their own;
//     - a last line with no line end after it;
//     - a UTF-8 byte order mark (EF BB BF) at the very start, which some
//       spreadsheet programs write: it is skipped;
//     - with quoted: true, a line break INSIDE double quotes is part of the
//       field and does not end the line (RFC 4180, section 2, rule 6). Being
//       inside quotes is tracked by counting quote characters: an escaped
//       quote is written as two ("") and so flips the state twice, which
//       leaves it where it was.
// Input:  onLine = function(bytes, start, end, lineNumber). The line is
//                  bytes[start .. end), without its line end. lineNumber
//                  counts from 1 and counts every line, blank ones too. The
//                  bytes are only valid during the call.
// Output: { push(chunk), end(), lines() }
//         push(chunk) = feed the next chunk;
//         end()       = say there are no more (delivers an unfinished last line);
//         lines()     = how many lines have been delivered so far.
// Cost:   O(bytes) time. A line inside one chunk is not copied; the buffer
//         for lines that cross chunks grows to the longest such line.
export function createLineSplitter(onLine, { quoted = false } = {}) {
  let carry = new Uint8Array(256);    // the start of a line whose end has not arrived yet
  let carried = 0;                    // how many bytes of `carry` are in use
  let lineNumber = 0;
  let inQuotes = false;               // inside a quoted field (only tracked if `quoted`)
  let first = true;                   // nothing delivered or carried yet: a BOM may follow

  function keep(chunk, from, to) {
    const needed = carried + (to - from);
    if (needed > carry.length) {
      const bigger = new Uint8Array(Math.max(needed, 2 * carry.length));
      bigger.set(carry.subarray(0, carried));
      carry = bigger;
    }
    carry.set(chunk.subarray(from, to), carried);
    carried = needed;
  }

  // Deliver bytes[start .. end) as one line, without a trailing \r.
  function deliver(bytes, start, end) {
    if (end > start && bytes[end - 1] === RETURN) end -= 1;
    lineNumber += 1;
    onLine(bytes, start, end, lineNumber);
  }

  function push(chunk) {
    let from = 0;
    if (first && chunk.length > 0) {
      // The mark is 3 bytes; a first chunk shorter than that is too rare to
      // handle (browsers hand over thousands of bytes at a time).
      if (chunk.length >= 3 && chunk[0] === 0xef && chunk[1] === 0xbb && chunk[2] === 0xbf) from = 3;
      first = false;
    }
    for (let at = from; at < chunk.length; at++) {
      const byte = chunk[at];
      if (quoted && byte === QUOTE) { inQuotes = !inQuotes; continue; }
      if (byte !== NEWLINE || inQuotes) continue;
      if (carried > 0) {                // the line began in an earlier chunk
        keep(chunk, from, at);
        deliver(carry, 0, carried);
        carried = 0;
      } else {
        deliver(chunk, from, at);
      }
      from = at + 1;
    }
    if (from < chunk.length) keep(chunk, from, chunk.length);
  }

  function end() {
    if (carried > 0) {
      deliver(carry, 0, carried);
      carried = 0;
    }
  }

  return { push, end, lines: () => lineNumber };
}

// readLines(file, onLine, options)
// What it is for: readChunks and createLineSplitter together: calls onLine
//   for every line of a (possibly gzipped) file.
// Input:  as readChunks (onProgress, signal) plus quoted, as createLineSplitter.
//         onLine may return false to stop reading early.
// Output: a promise of the number of lines delivered.
// Cost:   O(file size) time, memory of one chunk plus the longest line.
export async function readLines(file, onLine, { onProgress = null, signal = null, quoted = false } = {}) {
  let stop = false;
  const splitter = createLineSplitter((bytes, start, end, lineNumber) => {
    if (!stop && onLine(bytes, start, end, lineNumber) === false) stop = true;
  }, { quoted });
  await readChunks(file, (chunk) => { splitter.push(chunk); return !stop; }, { onProgress, signal });
  if (!stop) splitter.end();
  return splitter.lines();
}

const decoder = new TextDecoder('utf-8');

// textOf(bytes, start, end)
// What it is for: the text of a range of bytes (UTF-8), for the few places a
//   parser needs a string: a name, a label, part of an error message.
// Cost:   O(end - start); one string.
export function textOf(bytes, start = 0, end = bytes.length) {
  return decoder.decode(bytes.subarray(start, end));
}

// excerpt(bytes, start, end)
// What it is for: a line, or the front of a long one, for an error message.
export function excerpt(bytes, start, end, most = 60) {
  const text = textOf(bytes, start, Math.min(end, start + most));
  return end - start > most ? `${text}...` : text;
}

// createGrowable(Type, capacity)
// What it is for: a typed array of unknown final length, for when a parser
//   cannot know in advance how many entries it will keep. It doubles its
//   storage when full, so adding n values costs O(n) in total.
// Output: { push(value), length(), take() }; take() returns a typed array of
//   exactly the values pushed (a view of the storage, no copy) and must be
//   the last call.
export function createGrowable(Type, capacity = 1024) {
  let storage = new Type(Math.max(16, capacity));
  let used = 0;
  return {
    push(value) {
      if (used === storage.length) {
        const bigger = new Type(2 * storage.length);
        bigger.set(storage);
        storage = bigger;
      }
      storage[used++] = value;
    },
    length: () => used,
    take: () => storage.subarray(0, used),
  };
}
