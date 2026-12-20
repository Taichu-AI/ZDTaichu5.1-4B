/* Single source of truth for all ZDTaichu5.1-4B benchmark charts, tables & CSV exports. */
window.TAICHU_DATA = {
  links: {
    github: 'https://github.com/Taichu-AI/ZDTaichu5.1-4B',
    blog: 'https://taichu-ai.github.io/ZDTaichu5.1-4B',
    model: 'https://huggingface.co/TaichuAI/ZDTaichu5.1-4B',
    sftData: 'https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT',
    rlData: 'https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL'
  },

  /* -------------------------------------------------------------------------
   * 1. Embodied Manipulation: Full (with VLA, aligned with PyRUA)
   * ------------------------------------------------------------------------- */
  manipulationFull: {
    takeaway: {
      zh: '采用 PyRUA 框架含 VLA 工具模式，4B 参数的 ZDTaichu5.1-4B 在 LIBERO-PRO 达到 <strong>85.00%</strong>、RoboTwin 2.0 达到 <strong>64.00%</strong>，大幅领先 Qwen3.5-27B 与 DeepSeek-V4.1-Flash，表现紧咬 GPT-6 Astra。',
      en: 'Using the PyRUA framework in the With-VLA mode, the 4B ZDTaichu5.1-4B reaches <strong>85.00%</strong> on LIBERO-PRO and <strong>64.00%</strong> on RoboTwin 2.0, outperforming Qwen3.5-27B and DeepSeek-V4.1-Flash while approaching GPT-6 Astra.'
    },
    metrics: [
      { key: 'libero', label: 'LIBERO-PRO', unit: '%' },
      { key: 'robotwin', label: 'RoboTwin 2.0', unit: '%' },
      { key: 'robocasa', label: 'RoboCasa365', unit: '%' }
    ],
    chartModels: [
      'ZDTaichu5.1-4B',
      'GPT-6 Astra',
      'Qwen3.8-Flash-Next',
      'DeepSeek-V4.1-Flash-1017',
      'Qwen3.5-27B',
      'Qwen3.5-4B'
    ],
    rows: [
      { model: 'GPT-6 Astra',              tier: 'proprietary', scale: 'API',  catZh: '闭源大模型', catEn: 'Proprietary',     libero: 88.00, robotwin: 66.80, robocasa: 56.40 },
      { model: 'PyRUA-Lean Coder v0.1-4B', tier: 'agent',       scale: '4B',   catZh: '专用基线',   catEn: 'PyRUA baseline',  libero: 37.40, robotwin: 52.40, robocasa: 40.00 },
      { model: 'Qwen3.5-4B',               tier: 'open',        scale: '4B',   catZh: '开源模型',   catEn: 'Open-source',     libero: 13.50, robotwin: 14.00, robocasa: 26.80 },
      { model: 'Qwen3.5-27B',              tier: 'open',        scale: '27B',  catZh: '开源模型',   catEn: 'Open-source',     libero: 38.10, robotwin: 20.80, robocasa: 32.00 },
      { model: 'Qwen3.8-Flash-Next',       tier: 'open',        scale: 'Open', catZh: '开源模型',   catEn: 'Open-source',     libero: 75.00, robotwin: 62.00, robocasa: 37.20 },
      { model: 'DeepSeek-V4.1-Flash-1017', tier: 'open',        scale: 'Open', catZh: '开源模型',   catEn: 'Open-source',     libero: 70.50, robotwin: 57.60, robocasa: 47.10 },
      { model: 'ZDTaichu5.1-4B',           tier: 'ours',        scale: '4B',   catZh: '开源模型',   catEn: 'Open-source',     libero: 85.00, robotwin: 64.00, robocasa: 46.80, ours: true }
    ]
  },

  /* -------------------------------------------------------------------------
   * 2. Embodied Manipulation: No-VLA (native action control)
   * ------------------------------------------------------------------------- */
  manipulationNoVla: {
    takeaway: {
      zh: '不调用 VLA 工具、采用直接末端控制（Direct EEF Control）下，4B 参数的 ZDTaichu5.1-4B 在四项仿真基准上<strong>全面超越 27B 参数的 Fast RUA-27B*</strong>，并在 LIBERO-PRO（<strong>83.10%</strong>）反超 GPT-6 Astra。',
      en: 'Under Direct EEF Control without VLA tools, the 4B ZDTaichu5.1-4B <strong>outperforms the 27B Fast RUA-27B* across all four benchmarks</strong>, and surpasses GPT-6 Astra on LIBERO-PRO (<strong>83.10%</strong>).'
    },
    metrics: [
      { key: 'libero', label: 'LIBERO-PRO', unit: '%' },
      { key: 'robotwin', label: 'RoboTwin 2.0', unit: '%' },
      { key: 'robocasa', label: 'RoboCasa365', unit: '%' },
      { key: 'robodojoScore', label: 'RoboDojo', sub: 'Score / SR', unit: '' }
    ],
    chartModels: [
      'ZDTaichu5.1-4B',
      'GPT-6 Astra',
      'Fast RUA-27B*',
      'TinyAstral-4B',
      'PEAR-27B*'
    ],
    rows: [
      { model: 'GPT-6 Astra',   tier: 'proprietary', scale: 'API', catZh: '闭源大模型',   catEn: 'Proprietary',        libero: 82.00, robotwin: 66.40, robocasa: 36.40, robodojoScore: 58.20, robodojoSr: 51.62 },
      { model: 'TinyAstral-4B', tier: 'agent',       scale: '4B',  catZh: '小模型智能体', catEn: 'Small-model agents', libero: 78.30, robotwin: 62.80, robocasa: null,  robodojoScore: 2.60,  robodojoSr: 1.67  },
      { model: 'CaPtain-4B',    tier: 'agent',       scale: '4B',  catZh: '小模型智能体', catEn: 'Small-model agents', libero: 68.60, robotwin: 22.60, robocasa: null,  robodojoScore: 1.70,  robodojoSr: 0.80  },
      { model: 'PEAR-27B*',     tier: 'agent',       scale: '27B', catZh: '小模型智能体', catEn: 'Small-model agents', libero: 65.00, robotwin: 5.60,  robocasa: 1.18,  robodojoScore: 5.50,  robodojoSr: null  },
      { model: 'Fast RUA-27B*', tier: 'agent',       scale: '27B', catZh: '小模型智能体', catEn: 'Small-model agents', libero: 83.00, robotwin: 41.20, robocasa: 11.47, robodojoScore: 22.03, robodojoSr: 17.33 },
      { model: 'ZDTaichu5.1-4B',tier: 'ours',        scale: '4B',  catZh: '小模型智能体', catEn: 'Small-model agents', libero: 83.10, robotwin: 41.60, robocasa: 14.80, robodojoScore: 25.28, robodojoSr: 17.62, ours: true }
    ]
  },

  /* -------------------------------------------------------------------------
   * 3. RoboDojo Specialist Model
   * ------------------------------------------------------------------------- */
  robodojoSpecialist: {
    takeaway: {
      zh: 'RoboDojo 专项版以 4B 参数取得 <strong>38.77</strong> 完成度（任务成功率 <strong>34.17%</strong>），大幅领先 GPT-6 Astra (direct control)（+9.80）与 SenseNova-RoboRSI-27B*（+4.07），性能接近 Opus 5.5（39.40）。记忆与长程子项分别达到 <strong>71.00</strong> 和 <strong>36.13</strong>。',
      en: 'Our 4B RoboDojo specialist achieves a <strong>38.77</strong> completion score (<strong>34.17%</strong> SR), leading GPT-6 Astra (direct control) by +9.80 and SenseNova-RoboRSI-27B* by +4.07 while approaching Opus 5.5 (39.40). It scores <strong>71.00</strong> on memory and <strong>36.13</strong> on long-horizon tasks.'
    },
    rows: [
      { model: 'Fable 5.2',               labelZh: 'Fable 5.2',               labelEn: 'Fable 5.2',                   scale: 'API', score: 64.90, sr: null,  tier: 'proprietary' },
      { model: 'Opus 5.5',                labelZh: 'Opus 5.5',                labelEn: 'Opus 5.5',                    scale: 'API', score: 39.40, sr: null,  tier: 'proprietary' },
      { model: 'ZDTaichu5.1-4B',          labelZh: 'ZDTaichu5.1-4B 专项版',   labelEn: 'ZDTaichu5.1-4B (specialist)', scale: '4B',  score: 38.77, sr: 34.17, tier: 'ours', ours: true },
      { model: 'SenseNova-RoboRSI-27B*',  labelZh: 'SenseNova-RoboRSI-27B*',  labelEn: 'SenseNova-RoboRSI-27B*',      scale: '27B', score: 34.70, sr: null,  tier: 'open' },
      { model: 'GPT-6 Astra',             labelZh: 'GPT-6 Astra (direct control)', labelEn: 'GPT-6 Astra (direct control)', scale: 'API', score: 28.97, sr: 22.48, tier: 'proprietary' },
      { model: 'Fast RUA-27B',            labelZh: 'Fast RUA-27B',            labelEn: 'Fast RUA-27B',                scale: '27B', score: 6.39,  sr: 4.00,  tier: 'open' },
      { model: 'PEAR-27B',                labelZh: 'PEAR-27B',                labelEn: 'PEAR-27B',                    scale: '27B', score: 5.50,  sr: null,  tier: 'open' }
    ]
  },

  /* -------------------------------------------------------------------------
   * 4. General Multimodal & Spatial Understanding (14 benchmarks)
   * ------------------------------------------------------------------------- */
  vision: {
    takeaway: {
      zh: '在 14 项通用视觉与空间基准上，ZDTaichu5.1-4B 均分达到 <strong>71.06</strong>：13/14 项领先同规模 Qwen3.5-4B（空间与具身 7 项平均领先 <strong>+15.63</strong> 分），并越级超越 Gemma-4-31B（66.13）、ZDTaichu5.0-9B（69.36）、GPT-6-Luna（69.27）与 Gemini-4-Hydrogen（70.02）。',
      en: 'Across 14 general vision and spatial benchmarks, ZDTaichu5.1-4B achieves a <strong>71.06</strong> overall mean—outscoring Qwen3.5-4B on 13 of 14 tasks (<strong>+15.63</strong> average lead across the 7 spatial & embodied benchmarks) while surpassing Gemma-4-31B (66.13), ZDTaichu5.0-9B (69.36), GPT-6-Luna (69.27), and Gemini-4-Hydrogen (70.02).'
    },
    groups: [
      { id: 'peer4b', zh: '4B 同规模对比', en: '4B Peer Comparison', cols: ['zd51', 'qwen35_4b'] },
      { id: 'openLarge', zh: '开源中大模型', en: 'Larger Open Models', cols: ['zd50', 'gemma4', 'ds41', 'kimi3'] },
      { id: 'closed', zh: '闭源旗舰', en: 'Proprietary', cols: ['gpt6l', 'gem4h'] }
    ],
    models: [
      { id: 'zd51',      name: 'ZDTaichu5.1-4B',           short: 'ZDTaichu5.1', scale: '4B',      paramsB: 4,    group: 'peer4b',    ours: true },
      { id: 'qwen35_4b', name: 'Qwen3.5-4B',               short: 'Qwen3.5',     scale: '4B',      paramsB: 4,    group: 'peer4b' },
      { id: 'zd50',      name: 'ZDTaichu5.0-9B',           short: 'ZDTaichu5.0', scale: '9B',      paramsB: 9,    group: 'openLarge' },
      { id: 'gemma4',    name: 'Gemma-4-31B',              short: 'Gemma-4',     scale: '31B',     paramsB: 31,   group: 'openLarge' },
      { id: 'ds41',      name: 'DeepSeek-V4.1-Flash-1017', short: 'DeepSeek-V4.1', scale: 'Flash', paramsB: null, group: 'openLarge', refLine: true },
      { id: 'kimi3',     name: 'Kimi-K3',                  short: 'Kimi-K3',     scale: 'Flagship',paramsB: null, group: 'openLarge', refLine: true },
      { id: 'gpt6l',     name: 'GPT-6-Luna',               short: 'GPT-6-Luna',  scale: 'API',     paramsB: null, group: 'closed',    refLine: true },
      { id: 'gem4h',     name: 'Gemini-4-Hydrogen',        short: 'Gemini-4-H',  scale: 'API',     paramsB: null, group: 'closed',    refLine: true }
    ],
    areas: [
      {
        id: 'general_vision', domain: 'general',
        zh: '通用视觉', en: 'General Vision',
        benchmarks: [
          { name: 'MMStar',      scores: { zd51: 79.80, qwen35_4b: 76.93, zd50: 76.80, gemma4: 77.30, ds41: 80.80, kimi3: 81.53, gpt6l: 79.47, gem4h: 80.80 } },
          { name: 'AI2D',        scores: { zd51: 92.75, qwen35_4b: 88.05, zd50: 91.48, gemma4: 89.00, ds41: 92.58, kimi3: 93.46, gpt6l: 91.71, gem4h: 93.62 } },
          { name: 'RealWorldQA', scores: { zd51: 81.05, qwen35_4b: 78.69, zd50: 76.99, gemma4: 72.30, ds41: 80.65, kimi3: 83.79, gpt6l: 81.31, gem4h: 86.62 } },
          { name: 'OCRBench',    scores: { zd51: 86.90, qwen35_4b: 84.90, zd50: 85.50, gemma4: 86.10, ds41: 84.90, kimi3: 89.60, gpt6l: 79.60, gem4h: 88.10 } }
        ]
      },
      {
        id: 'multimodal_math', domain: 'general',
        zh: '多模态推理', en: 'Multimodal Reasoning',
        benchmarks: [
          { name: 'MathVista Mini',             scores: { zd51: 86.40, qwen35_4b: 84.40, zd50: 84.50, gemma4: 79.30, ds41: 85.40, kimi3: 89.70, gpt6l: 82.80, gem4h: 85.80 } },
          { name: 'WeMath',                     scores: { zd51: 77.81, qwen35_4b: 78.00, zd50: 75.90, gemma4: 83.43, ds41: 87.24, kimi3: 86.19, gpt6l: 81.24, gem4h: 81.62 } },
          { name: 'MathVerse Mini Vision Only', scores: { zd51: 82.61, qwen35_4b: 80.84, zd50: 76.40, gemma4: 77.54, ds41: 84.90, kimi3: 84.26, gpt6l: 83.88, gem4h: 84.14 } }
        ]
      },
      {
        id: 'basic_spatial', domain: 'spatial',
        zh: '基础空间感知', en: 'Basic Spatial Perception',
        benchmarks: [
          { name: 'SparBench', scores: { zd51: 58.98, qwen35_4b: 40.37, zd50: 51.82, gemma4: 46.60, ds41: 55.77, kimi3: 66.23, gpt6l: 53.14, gem4h: 51.26 } }
        ]
      },
      {
        id: 'complex_spatial', domain: 'spatial',
        zh: '复杂空间推理', en: 'Complex Spatial Reasoning',
        benchmarks: [
          { name: 'VSI-Bench',     scores: { zd51: 57.24, qwen35_4b: 34.91, zd50: 59.69, gemma4: 48.10, ds41: 53.48, kimi3: 63.10, gpt6l: 53.56, gem4h: 45.44 } },
          { name: 'MMSI-Bench',    scores: { zd51: 40.60, qwen35_4b: 31.30, zd50: 47.20, gemma4: 37.00, ds41: 49.40, kimi3: 53.50, gpt6l: 45.40, gem4h: 48.70 } },
          { name: 'MindCube-tiny', scores: { zd51: 74.33, qwen35_4b: 50.77, zd50: 78.27, gemma4: 63.30, ds41: 73.56, kimi3: 88.94, gpt6l: 71.44, gem4h: 69.62 } },
          { name: 'ViewSpatial',   scores: { zd51: 62.27, qwen35_4b: 45.54, zd50: 62.50, gemma4: 45.30, ds41: 62.66, kimi3: 57.49, gpt6l: 48.23, gem4h: 60.75 } }
        ]
      },
      {
        id: 'embodied_scene', domain: 'spatial',
        zh: '具身场景理解', en: 'Embodied Scene Understanding',
        benchmarks: [
          { name: 'ERQA',             scores: { zd51: 51.50, qwen35_4b: 41.75, zd50: 48.00, gemma4: 57.50, ds41: 60.50, kimi3: 64.75, gpt6l: 62.25, gem4h: 57.25 } },
          { name: 'RoboSpatial-Home', scores: { zd51: 62.57, qwen35_4b: 53.43, zd50: 56.00, gemma4: 63.00, ds41: 60.86, kimi3: 61.71, gpt6l: 55.71, gem4h: 46.57 } }
        ]
      }
    ]
  },

  /* -------------------------------------------------------------------------
   * 5. Embodied Foundation Model Comparison (5 benchmarks)
   *    CV-Bench for ZDTaichu5.1-4B = (84.97 [2D] + 93.58 [3D]) / 2 = 89.28
   * ------------------------------------------------------------------------- */
  embodied: {
    takeaway: {
      zh: '在 5 项主流具身空间基准横向对比中，4B 参数的 ZDTaichu5.1-4B 以 <strong>64.57</strong> 均分位列<strong>第一</strong>，领先 Cosmos3 Nano（+3.05）以及多款 7B–8B 具身专用模型。点击左侧任意模型可实时对比分项差异。',
      en: 'Across 5 embodied spatial benchmarks, the 4B ZDTaichu5.1-4B ranks <strong>#1</strong> with a <strong>64.57</strong> mean—leading Cosmos3 Nano (+3.05) and multiple 7B–8B embodied models. Click any model on the left to inspect head-to-head deltas.'
    },
    benchmarks: ['RoboSpatial-Home', 'VSI-Bench', 'ViewSpatial', 'ERQA', 'CV-Bench'],
    models: [
      { id: 'zd51',     name: 'ZDTaichu5.1-4B',       scale: '4B',  ours: true, scores: [62.57, 57.24, 62.27, 51.50, 89.28] },
      { id: 'cosmos3',  name: 'Cosmos3 Nano',         scale: 'Nano',            scores: [66.40, 50.40, 55.00, 47.50, 88.30] },
      { id: 'acebrain', name: 'ACE-Brain-0.5 (8B)',   scale: '8B',              scores: [65.90, 57.90, 48.30, 45.30, 85.00] },
      { id: 'emr15',    name: 'Embodied-R1.5 (8B)',   scale: '8B',              scores: [72.00, 56.30, 43.90, 42.30, 86.90] },
      { id: 'rb25',     name: 'RoboBrain 2.5 (8B)',   scale: '8B',              scores: [67.30, 43.90, 39.30, 44.30, 88.00] },
      { id: 'mimo',     name: 'MiMo Embodied (7B)',   scale: '7B',              scores: [60.10, 45.00, 39.70, 44.80, 89.40] }
    ]
  }
};
