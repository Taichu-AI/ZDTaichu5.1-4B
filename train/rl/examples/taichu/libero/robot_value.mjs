import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Evidence sandbox + submission channel for the state-value review.
//
// The reviewer may read the exported evidence and must submit exactly one JSON
// document.  Submission goes through a dedicated tool that writes the file with
// a direct, in-place write instead of the generic `write` tool: the generic tool
// stages into a temp directory and renames, and a rename across directories can
// fail with EXDEV on shared filesystems, which would cost a whole review.
// Every image actually opened is recorded so the caller can require that the
// cited evidence was seen rather than guessed.
export const name = 'value-evidence';
export const inject = ['tools', 'fs', 'attachments'];

const READ_TOOLS = ['read', 'read_image'];
const SUBMIT = 'submit_values';

// The tool definition is written out by hand (identical to what
// @deepseek-ai/dsh-tools#defineTool produces for this schema) because a plugin
// loaded by absolute path cannot resolve the harness package by name.
const SUBMIT_TOOL = {
  name: SUBMIT,
  description:
    'Validate and submit the completed state-value review. Writes output/result.json only on success. ' +
    'If rejected, correct the reported violation and resubmit the full object in this session. ' +
    'Reply Done only after a successful submission.',
  parameters: {
    type: 'object',
    properties: {
      result: {
        type: 'object',
        description:
          'The full review: {episode_id, milestones:[{id,description}], ' +
          'turns:[{turn,value,event,retained,evidence,budget_pressure?}], frames:[...]}.',
      },
    },
    required: ['result'],
    additionalProperties: false,
  },
  // The harness validates what execute() returns against this schema and then
  // calls render() to build the model-facing content blocks.  render must return
  // an ARRAY of blocks; returning a bare string makes the harness report a
  // formatting error even though the file was written.
  output: {
    schema: {
      type: 'object',
      additionalProperties: false,
      required: ['path', 'turns', 'frames'],
      properties: {
        path: { type: 'string', description: 'Where the review was written.' },
        turns: { type: 'integer', description: 'How many turn values were recorded.' },
        frames: { type: 'integer', description: 'How many frames were cited.' },
      },
    },
    render(_args, value) {
      return [
        {
          type: 'text',
          text:
            `Recorded ${value.turns} turn values in ${value.path} (${value.frames} frames cited). ` +
            'Reply "Done".',
        },
      ];
    },
  },
};

export function apply(ctx) {
  const root = fs.realpathSync(process.cwd());
  const overview = JSON.parse(fs.readFileSync(path.join(root, 'data', 'overview.json'), 'utf8'));
  const validator = path.join(path.dirname(fileURLToPath(import.meta.url)), 'robot_value.py');
  const audit = process.env.VALUE_DSH_AUDIT;
  const maxReads = Number(process.env.VALUE_DSH_MAX_READS || 120);
  const admitted = new Map();
  const viewed = new Set();
  let reads = 0;
  let submitted = 0;
  const log = event => {
    if (audit) fs.appendFileSync(audit, JSON.stringify(event) + '\n');
  };

  ctx.tools.register({
    ...SUBMIT_TOOL,
    async execute(args) {
      const payload = args?.result;
      if (payload === null || typeof payload !== 'object' || Array.isArray(payload)) {
        throw new Error('result must be a JSON object');
      }
      const turns = payload.turns;
      if (!Array.isArray(turns) || turns.length === 0) {
        throw new Error('result.turns must be a non-empty array');
      }
      for (const row of turns) {
        if (row === null || typeof row !== 'object') throw new Error('every turn must be an object');
        if (!Number.isInteger(row.turn)) throw new Error('every turn needs an integer "turn"');
        if (typeof row.value !== 'number' || !Number.isFinite(row.value)) {
          throw new Error(`turn ${row.turn} needs a finite numeric "value"`);
        }
        if (row.value < 0 || row.value > 1) {
          throw new Error(`turn ${row.turn} value ${row.value} is outside [0, 1]`);
        }
      }
      const frames = payload.frames ?? [];
      if (!Array.isArray(frames)) throw new Error('frames must be an array');
      const unread = frames.filter(file => !viewed.has(file));
      if (unread.length) {
        throw new Error(
          `frames cites images that were never opened with read_image: ${unread.join(', ')}. ` +
            'Open them, or remove them from the citation and submit again.',
        );
      }
      if (!viewed.size) {
        throw new Error('Open at least one image with read_image before submitting.');
      }
      // Reuse Python's authoritative validator instead of maintaining a second
      // set of curve rules in JavaScript. Rejections reach the model as tool errors.
      const checked = await new Promise((resolve, reject) => {
        const child = execFile(process.env.VALUE_DSH_PYTHON || 'python3', [validator],
          { timeout: 10000, maxBuffer: 1024 * 1024 }, (error, stdout) => {
            if (error) return reject(error);
            try { resolve(JSON.parse(stdout)); } catch (error) { reject(error); }
          });
        child.stdin.on('error', () => {}); // execFile reports early process exits.
        child.stdin.end(JSON.stringify({ result: payload, episode_id: overview.episode_id,
          n_turns: overview.n_turns, viewed_frames: [...viewed] }));
      });
      if (!checked.ok) {
        log({ rejected: true, error: checked.error });
        throw new Error(`Review validation failed: ${checked.error}. ` +
          'Correct the review using the evidence and call submit_values again in this session.');
      }
      const target = path.join(root, 'output', 'result.json');
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.writeFileSync(target, JSON.stringify(payload, null, 1) + '\n', { encoding: 'utf8' });
      submitted += 1;
      log({ submitted: true, turns: turns.length, frames: frames.length });
      return { path: 'output/result.json', turns: turns.length, frames: frames.length };
    },
  });

  ctx.on('agent/created', ({ agent }) => {
    const required = [...READ_TOOLS, SUBMIT];
    const missing = required.filter(toolName => !agent.ctx.tools.get(toolName));
    if (missing.length) throw Error(`Missing state-value evidence tools: ${missing.join(', ')}`);
    agent.ctx.tools.restrict({ allow: required });
  });

  ctx.tools.guard(exec => {
    try {
      if (![...READ_TOOLS, SUBMIT].includes(exec.name)) throw Error('Tool unavailable for value review');
      if (exec.name === SUBMIT) return;
      const absolute = path.resolve(root, exec.arguments.file_path);
      const relative = path.relative(root, absolute);
      if (!relative.startsWith('data' + path.sep)) throw Error('Read only files under data/');
      if (fs.realpathSync(absolute) !== absolute) throw Error('Read only regular evidence files');
      if (++reads > maxReads) throw Error('Read budget reached. Submit the result now.');
      if (exec.name === 'read_image') admitted.set(exec.callId, relative);
    } catch (error) {
      return error.message;
    }
  });

  ctx.on('tools/result', (exec, result) => {
    if (result.error === undefined && admitted.has(exec.callId)) {
      const file = admitted.get(exec.callId);
      viewed.add(file);
      log({ image: file });
    }
  });

  log({ loaded: true });
  ctx.provide('valueEvidence', { root, submissions: () => submitted });
}
