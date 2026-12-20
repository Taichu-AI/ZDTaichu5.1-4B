// Exercise the actual plugin tool with a small DSH context double, without a model.
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const request = JSON.parse(fs.readFileSync(0, 'utf8'));
const { apply } = await import(pathToFileURL(request.plugin).href);
const handlers = new Map();
let tool, guard, provided;
const ctx = {
  tools: { register(value) { tool = value; }, guard(value) { guard = value; } },
  on(name, handler) { handlers.set(name, handler); },
  provide(_name, value) { provided = value; },
};
apply(ctx);
const read = { name: 'read_image', arguments: { file_path: 'data/images/initial.jpg' }, callId: 'image-1' };
const denied = guard(read);
if (denied) throw new Error(denied);
handlers.get('tools/result')(read, {});
const results = [];
for (const payload of request.payloads) {
  let result;
  try {
    result = { ok: true, output: await tool.execute({ result: payload }) };
  } catch (error) {
    result = { ok: false, error: error.message };
  }
  results.push({ ...result, fileExists: fs.existsSync('output/result.json'), submissions: provided.submissions() });
}
console.log(JSON.stringify({ results, saved: JSON.parse(fs.readFileSync('output/result.json', 'utf8')) }));
