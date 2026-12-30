const { test } = require('node:test');
const { strict: assert } = require('node:assert');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');

test('setInput is called before the try block in sendMessage', () => {
  // Resolve relative to the repo root, not the test file location
  const code = readFileSync(resolve(__dirname, '..', 'app', 'page.tsx'), 'utf-8');
  
  const setInputPos = code.indexOf('setInput("")');
  const tryPos = code.indexOf('try {');
  
  // In the fixed code, setInput("") is called before the try block
  // so it always executes, even if the API call throws
  assert(setInputPos < tryPos, 
    `setInput("") at position ${setInputPos} should be before try { at position ${tryPos}`);
});
