import assert from "node:assert/strict";

export function assertFields(actual, expected) {
  for (const [field, value] of Object.entries(expected)) {
    assert.deepEqual(actual[field], value, field);
  }
}
