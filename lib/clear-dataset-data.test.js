import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isDroppableSchemaName, datasetSchemaName } from './clear-dataset-data.js';

test('only ds_* schemas are droppable', () => {
  assert.equal(isDroppableSchemaName('ds_my_study'), true);
  assert.equal(isDroppableSchemaName('ds_sample_fitbit_csv'), true);
  assert.equal(isDroppableSchemaName('w4h'), false);
  assert.equal(isDroppableSchemaName('public'), false);
  assert.equal(isDroppableSchemaName('pg_toast'), false);
  assert.equal(isDroppableSchemaName('ds_; drop table w4h.datasets'), false);
  assert.equal(isDroppableSchemaName('DS_UP'), false);
});

test('canonical ingest schema is droppable', () => {
  const name = datasetSchemaName('My Study!');
  assert.equal(name, 'ds_my_study');
  assert.equal(isDroppableSchemaName(name), true);
});
