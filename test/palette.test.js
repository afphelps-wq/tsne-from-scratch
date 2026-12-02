// src/palette.js: the colors for uploaded label columns, and folding a column
// with too many categories into the largest ones plus "Other".

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LABEL_PALETTE, OTHER_COLOR, OTHER_NAME, NO_LABEL_COLOR, foldCategories } from '../src/palette.js';

// A label column with the given category sizes: sizes[c] cells of category c,
// one category after the other. Names are 'cat0', 'cat1', ...
function column(sizes) {
  const codes = [];
  sizes.forEach((size, code) => { for (let i = 0; i < size; i++) codes.push(code); });
  return { codes: Int32Array.from(codes), categories: sizes.map((_, code) => `cat${code}`) };
}

// How many cells each category of a folded column has.
function countByName({ codes, categories }) {
  const counts = Object.fromEntries(categories.map((name) => [name, 0]));
  for (const code of codes) counts[categories[code]] += 1;
  return counts;
}

test('the palette is 20 different #rrggbb colors, and gray is not one of them', () => {
  assert.equal(LABEL_PALETTE.length, 20);
  for (const color of [...LABEL_PALETTE, OTHER_COLOR, NO_LABEL_COLOR]) assert.match(color, /^#[0-9a-f]{6}$/);
  assert.equal(new Set(LABEL_PALETTE).size, 20);
  assert.ok(!LABEL_PALETTE.includes(OTHER_COLOR));
});

test('a few categories: ordered largest first, one palette color each, nothing folded', () => {
  const { codes, categories } = column([3, 10, 5]);
  const folded = foldCategories(codes, categories);
  assert.deepEqual(folded.categories, ['cat1', 'cat2', 'cat0']);
  assert.deepEqual(folded.colors, LABEL_PALETTE.slice(0, 3));
  assert.equal(folded.folded, 0);
  assert.ok(folded.codes instanceof Int32Array);
  assert.equal(folded.codes.length, 18);
  assert.deepEqual(countByName(folded), { cat1: 10, cat2: 5, cat0: 3 });
  // Each cell is still in the category it was in.
  for (let i = 0; i < codes.length; i++) assert.equal(folded.categories[folded.codes[i]], categories[codes[i]]);
});

test('categories of the same size keep the order they were listed in', () => {
  const { codes, categories } = column([4, 7, 4, 7]);
  assert.deepEqual(foldCategories(codes, categories).categories, ['cat1', 'cat3', 'cat0', 'cat2']);
});

test('a category with no cells is dropped', () => {
  const { codes, categories } = column([2, 0, 5]);
  const folded = foldCategories(codes, categories);
  assert.deepEqual(folded.categories, ['cat2', 'cat0']);
  assert.equal(folded.folded, 0);
});

test('exactly 20 categories all keep a color', () => {
  const sizes = Array.from({ length: 20 }, (_, c) => 20 - c);
  const { codes, categories } = column(sizes);
  const folded = foldCategories(codes, categories);
  assert.equal(folded.categories.length, 20);
  assert.equal(folded.folded, 0);
  assert.deepEqual(folded.colors, LABEL_PALETTE);
  assert.ok(!folded.categories.includes(OTHER_NAME));
});

test('more than 20 categories: the 19 largest keep colors and the rest become "Other" in gray', () => {
  // 25 categories of sizes 1, 2, ..., 25, listed smallest first.
  const sizes = Array.from({ length: 25 }, (_, c) => c + 1);
  const { codes, categories } = column(sizes);
  const folded = foldCategories(codes, categories);

  assert.equal(folded.categories.length, 20, '19 kept + Other');
  assert.equal(folded.folded, 6, 'the six smallest were folded');
  // Kept: sizes 25 down to 7, which are cat24 down to cat6, largest first.
  assert.deepEqual(folded.categories.slice(0, 19), Array.from({ length: 19 }, (_, rank) => `cat${24 - rank}`));
  assert.equal(folded.categories[19], OTHER_NAME);
  assert.deepEqual(folded.colors.slice(0, 19), LABEL_PALETTE.slice(0, 19));
  assert.equal(folded.colors[19], OTHER_COLOR);

  const counts = countByName(folded);
  assert.equal(counts[OTHER_NAME], 1 + 2 + 3 + 4 + 5 + 6);
  assert.equal(counts.cat24, 25);
  assert.equal(counts.cat6, 7);
  assert.equal(folded.codes.length, codes.length, 'no cell is lost');
  // Every cell is in its own category if that was kept, in Other if not.
  for (let i = 0; i < codes.length; i++) {
    const expected = codes[i] >= 6 ? categories[codes[i]] : OTHER_NAME;
    assert.equal(folded.categories[folded.codes[i]], expected);
  }
});

test('21 categories fold two, not one: Other needs a slot of its own', () => {
  const { codes, categories } = column(Array.from({ length: 21 }, (_, c) => 30 - c));
  const folded = foldCategories(codes, categories);
  assert.equal(folded.categories.length, 20);
  assert.equal(folded.folded, 2);
  assert.equal(countByName(folded)[OTHER_NAME], 11 + 10);
});

test('maxColors can be lowered', () => {
  const { codes, categories } = column([9, 8, 7, 6, 5]);
  const folded = foldCategories(codes, categories, 3);
  assert.deepEqual(folded.categories, ['cat0', 'cat1', OTHER_NAME]);
  assert.deepEqual(folded.colors, [LABEL_PALETTE[0], LABEL_PALETTE[1], OTHER_COLOR]);
  assert.equal(folded.folded, 3);
  assert.throws(() => foldCategories(codes, categories, 1), /maxColors must be a whole number from 2 to 20/);
  assert.throws(() => foldCategories(codes, categories, 21), /maxColors/);
});

test('a kept category that is itself called "Other" is not confused with the folded one', () => {
  const codes = Int32Array.from([0, 0, 0, 1, 1, 2, 3]);
  const folded = foldCategories(codes, ['Other', 'B', 'C', 'D'], 3);
  assert.deepEqual(folded.categories, ['Other', 'B', 'Other (combined)']);
  assert.deepEqual(countByName(folded), { Other: 3, B: 2, 'Other (combined)': 2 });
});

test('folding is the same every time, and a bad code is refused', () => {
  const { codes, categories } = column(Array.from({ length: 30 }, (_, c) => (c * 7) % 11 + 1));
  assert.deepEqual(foldCategories(codes, categories), foldCategories(codes, categories));
  assert.throws(() => foldCategories(Int32Array.from([0, 3]), ['a', 'b']), /label code 3 of cell 1 is not a category number from 0 to 1/);
  assert.throws(() => foldCategories([0, -1], ['a', 'b']), /label code -1/);
});
