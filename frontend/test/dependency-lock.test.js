const { test } = require('node:test');
const { strict: assert } = require('node:assert');

// Simple semver comparison for major.minor.patch versions
function compareVersions(actual, floor) {
  const actualParts = actual.split('.').map(Number);
  const floorParts = floor.split('.').map(Number);
  
  for (let i = 0; i < 3; i++) {
    const a = actualParts[i] || 0;
    const f = floorParts[i] || 0;
    if (a > f) return 1;
    if (a < f) return -1;
  }
  return 0;
}

// The patched-version floors from the task dependency changes
// plus the vulnerability fix version floors
// Keys match the package-lock.json package keys (node_modules/${name})
const floors = {
  'node_modules/cross-spawn': '7.1.0',
  'node_modules/brace-expansion': '5.0.11',
  'node_modules/browserslist': '4.28.6',
  'node_modules/js-yaml': '4.3.1',
  'node_modules/zod': '4.6.6',
  'node_modules/next': '16.5.3',
  'node_modules/eslint-config-next': '16.5.3',
  'node_modules/nanoid': '3.3.20',
  'node_modules/postcss': '8.5.35',
  'node_modules/sharp': '0.35.6',
  'node_modules/source-map-js': '1.3.0'
};

test('named dependencies meet their patched-version floors', () => {
  const lock = require('../package-lock.json');

  for (const [name, floor] of Object.entries(floors)) {
    const actual = lock.packages[name]?.version;
    assert.ok(actual, `${name} is missing from package-lock.json`);
    assert.ok(
      compareVersions(actual, floor) >= 0,
      `${name} ${actual} is below required ${floor}`
    );
  }
});
