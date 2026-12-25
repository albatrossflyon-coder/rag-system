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
const floors = {
  next: '16.5.3',
  'eslint-config-next': '16.5.3',
  nanoid: '3.3.20',
  postcss: '8.5.35',
  sharp: '0.35.6',
  'source-map-js': '1.3.0',
  // Security floors named in card 1601
  'postcss-selector-parser': '6.1.6',
  semver: '7.8.6',
  minimatch: '11.0.8'
};

// Read package-lock.json from frontend
const fs = require('node:fs');
const path = require('node:path');
const lock = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'frontend', 'package-lock.json'), 'utf8'));

test('named dependencies meet their patched-version floors', () => {
  for (const [name, floor] of Object.entries(floors)) {
    // Check in packages section
    const actual = lock.packages[`node_modules/${name}`]?.version;
    // Also check in dependencies section
    const actualDeps = lock.dependencies ? lock.dependencies[name] : null;
    const actualVersion = actual || actualDeps?.version;
    
    assert.ok(actualVersion, `${name} is missing from package-lock.json`);
    assert.ok(
      compareVersions(actualVersion, floor) >= 0,
      `${name} ${actualVersion} is below required ${floor}`
    );
  }
});
