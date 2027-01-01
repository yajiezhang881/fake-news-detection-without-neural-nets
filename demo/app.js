/* FakeSV Without Neural Nets — 100% client-side port of detector.py (96 lines) */
(function () {
  "use strict";

  // Exact frozen weights from detector.py (intercept, 13 measurements, then 13 squares)
  const WEIGHTS = [
    -0.9284452601364601, -0.44538189718709525, -0.49594310670644276,
    -0.27638465232286946, 0.4872516624510705, 0.2340274755774447,
    1.2160613369413544, -0.06737146316923935, -0.4134502376916837,
    0.2923772875155692, 0.5192846144672374, 0.11319249657636181,
    0.8040466889564415, 0.632124854288197, 0.30175992891903297,
    0.29294744919641985, 0.20882919701489744, -0.34435397276559293,
    0.43017813219734696, 0.9152968488318692, 0.4303407827487182,
    0.2998661061718137, 0.027750910055034404, -0.3730864790997403,
    -0.11423497692696893, -0.05103202955500163, -0.9724276103036138,
  ];

  const FEATURE_NAMES = [
    "cov2", "nov4", "earlymass", "head",
    "tdiv", "tgini", "tedge_eff", "principal",
    "a/(a+20)", "b/(b+50)", "min/max_len", "title_digit", "ocr_digit",
  ];

  // ---------- Exact detector.py mathematical core ----------
  function isCJK(ch) {
    const code = ch.charCodeAt(0);
    return code >= 0x3400 && code <= 0x9fff;
  }

  function tokens(s) {
    const norm = (s || "").normalize("NFKC");
    let out = "";
    for (let i = 0; i < norm.length; i++) {
      if (isCJK(norm[i])) out += norm[i];
    }
    return out;
  }

  function terms(title, ocr, principal) {
    const t = tokens(title);
    const o = tokens(ocr);

    const A = new Set();
    for (let i = 0; i < t.length - 1; i++) A.add(t.slice(i, i + 2));

    const B = [];
    for (let i = 0; i < o.length - 1; i++) B.push(o.slice(i, i + 2));

    const C = new Set();
    for (let i = 0; i < t.length - 3; i++) C.add(t.slice(i, i + 4));

    const D = new Set();
    for (let i = 0; i < o.length - 3; i++) D.add(o.slice(i, i + 4));

    const first = new Map();
    for (let j = 0; j < B.length; j++) {
      const e = B[j];
      if (A.has(e) && !first.has(e)) first.set(e, j);
    }

    const cov = A.size && B.length ? first.size / A.size : 0.5;

    let dMinusC = 0;
    if (C.size && D.size) {
      for (const g of D) if (!C.has(g)) dMinusC++;
    }
    const nov = C.size && D.size ? dMinusC / D.size : 0.5;

    let early = 0.5;
    if (A.size && B.length) {
      let acc = 0;
      for (const j of first.values()) acc += 1 - (j + 0.5) / B.length;
      early = acc / A.size;
    }

    let head = 0.5;
    if (first.size) {
      let mn = Infinity;
      for (const j of first.values()) if (j < mn) mn = j;
      head = mn / B.length;
    }

    const charCounter = new Map();
    for (let i = 0; i < t.length; i++) {
      const c = t[i];
      charCounter.set(c, (charCounter.get(c) || 0) + 1);
    }
    const counts = Array.from(charCounter.values()).sort((a, b) => a - b);
    const n = t.length;
    const v = counts.length;
    const div = n ? v / n : 0.5;

    let gini = 0.5;
    if (n) {
      let gsum = 0;
      for (let i = 0; i < v; i++) gsum += (2 * i - v + 1) * counts[i];
      gini = gsum / (v * n);
    }

    const deg = new Map();
    for (const edge of A) {
      for (let k = 0; k < edge.length; k++) {
        const c = edge[k];
        deg.set(c, (deg.get(c) || 0) + 1);
      }
    }
    let eff = 0.5;
    if (deg.size) {
      let s1 = 0, s2 = 0;
      for (const val of deg.values()) {
        s1 += val;
        s2 += val * val;
      }
      eff = (s1 * s1) / (v * s2);
    }

    return {
      cov2: cov,
      nov4: nov,
      earlymass: early,
      head: head,
      tdiv: div,
      tgini: gini,
      tedge_eff: eff,
      principal: principal,
    };
  }

  function ratio(a, b) {
    return a + b ? a / (a + b) : 0.5;
  }
  function harmonic(a, b) {
    return a + b ? (2 * a * b) / (a + b) : 0.0;
  }
  function odds(a, b) {
    return ratio(a * (1 - b), b * (1 - a));
  }

  function value(f) {
    const relation = Math.sqrt(harmonic(f.cov2, f.nov4) * ratio(f.earlymass, f.head));
    const texture = harmonic(odds(f.tdiv, f.tgini), odds(f.tedge_eff, f.principal));
    return {
      raw: Math.round(relation * texture * 1e12) / 1e12,
      relation,
      texture,
    };
  }

  function countDigits(s) {
    let c = 0;
    for (let i = 0; i < s.length; i++) {
      const code = s.charCodeAt(i);
      if (code >= 48 && code <= 57) c++;
    }
    return c;
  }

  function classify(title, ocr, principal, limit) {
    const f = terms(title, ocr, principal);
    const { raw, relation, texture } = value(f);
    const t = title || "";
    const o = ocr || "";
    let a = 0, b = 0;
    for (let i = 0; i < t.length; i++) if (isCJK(t[i])) a++;
    for (let i = 0; i < o.length; i++) if (isCJK(o[i])) b++;

    const x = [
      f.cov2, f.nov4, f.earlymass, f.head,
      f.tdiv, f.tgini, f.tedge_eff, f.principal,
      a / (a + 20),
      b / (b + 50),
      Math.min(a, b) / Math.max(a, b, 1),
      countDigits(t) / Math.max(t.length, 1),
      countDigits(o) / Math.max(o.length, 1),
    ];

    const z = [1, ...x, ...x.map((v) => v * v)];
    let residual = 0;
    for (let i = 0; i < WEIGHTS.length; i++) residual += WEIGHTS[i] * z[i];

    const clamped = Math.max(-limit, Math.min(limit, residual));
    const score = Math.max(0, Math.min(1, raw + clamped));

    const contribs = [{ name: "intercept", val: 1, lin: WEIGHTS[0], quad: 0, sum: WEIGHTS[0] }];
    for (let i = 0; i < 13; i++) {
      const lin = WEIGHTS[1 + i] * x[i];
      const quad = WEIGHTS[14 + i] * x[i] * x[i];
      contribs.push({ name: FEATURE_NAMES[i], val: x[i], lin, quad, sum: lin + quad });
    }

    return {
      label: score > 0.5 ? "真" : "假",
      score_real: score,
      formula: raw,
      correction: score - raw,
      confidence: 0.5 + Math.abs(score - 0.5),
      terms: f,
      _meta: { relation, texture, rawResidual: residual, contribs, a, b },
    };
  }

  // ---------- Symmetric KxK Jacobi eigensolver for Gram matrix X @ X.T ----------
  function computeSpectrumFromFrames(grayFrames) {
    const K = grayFrames.length;
    if (K < 3) return { principal: 0.5, eigs: [1], partial: true };
    const D = grayFrames[0].length;

    // Normalize to [0, 1] and subtract per-frame mean
    const X = new Array(K);
    for (let k = 0; k < K; k++) {
      const src = grayFrames[k];
      const row = new Float64Array(D);
      let mean = 0;
      for (let j = 0; j < D; j++) mean += src[j];
      mean /= D * 255.0;
      for (let j = 0; j < D; j++) row[j] = src[j] / 255.0 - mean;
      X[k] = row;
    }

    // Build symmetric K x K Gram matrix G = X @ X.T
    const G = Array.from({ length: K }, () => new Float64Array(K));
    for (let i = 0; i < K; i++) {
      for (let j = i; j < K; j++) {
        let dot = 0;
        const xi = X[i], xj = X[j];
        for (let d = 0; d < D; d++) dot += xi[d] * xj[d];
        G[i][j] = dot;
        G[j][i] = dot;
      }
    }

    // Cyclic Jacobi iterations
    for (let sweep = 0; sweep < 50; sweep++) {
      let maxOff = 0;
      for (let p = 0; p < K - 1; p++) {
        for (let q = p + 1; q < K; q++) {
          const apq = G[p][q];
          if (Math.abs(apq) > maxOff) maxOff = Math.abs(apq);
          if (Math.abs(apq) < 1e-13) continue;
          const app = G[p][p], aqq = G[q][q];
          const tau = (aqq - app) / (2 * apq);
          const t = tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
          const c = 1 / Math.sqrt(1 + t * t);
          const s = t * c;
          G[p][p] = app - t * apq;
          G[q][q] = aqq + t * apq;
          G[p][q] = G[q][p] = 0;
          for (let r = 0; r < K; r++) {
            if (r === p || r === q) continue;
            const arp = G[r][p], arq = G[r][q];
            G[r][p] = G[p][r] = c * arp - s * arq;
            G[r][q] = G[q][r] = s * arp + c * arq;
          }
        }
      }
      if (maxOff < 1e-12) break;
    }

    const eigs = [];
    for (let i = 0; i < K; i++) eigs.push(Math.max(0, G[i][i]));
    eigs.sort((a, b) => b - a);
    const total = eigs.reduce((acc, v) => acc + v, 0);
    return {
      principal: total > 1e-12 ? eigs[0] / total : 0.5,
      eigs: total > 1e-12 ? eigs.map((v) => v / total) : [1],
      partial: false,
    };
  }

  // Export core for Node.js parity tests when required outside browser
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { tokens, terms, value, classify, computeSpectrumFromFrames, WEIGHTS };
    return;
  }

  // ---------- Synthetic copyright-free built-in examples ----------
  const EXAMPLES = [
    {
      id: "official_real",
      enTitle: "Official Bulletin",
      zhTitle: "官方通报实拍",
      enSub: "Dynamic scenes · High alignment",
      zhSub: "多镜头动态 · 标题OCR高度一致",
      kind: "dynamic_news",
      title: "气象台发布强降雨蓝色预警，多地应急部门启动防汛四级响应",
      ocr: "气象台发布强降雨蓝色预警 预计未来24小时局部降雨量达80毫米 多地应急部门启动防汛四级响应 交警在积水路段开展交通疏导 提醒市民减少外出注意出行安全 气象台持续跟踪最新雨情变化",
    },
    {
      id: "field_real",
      enTitle: "Field Report",
      zhTitle: "现场新闻报道",
      enSub: "Multi-shot motion · Factual digits",
      zhSub: "实拍画面变化 · 事实细节丰富",
      kind: "field_camera",
      title: "新建跨江大桥主桥今日顺利合龙，预计明年通车缩短车程40分钟",
      ocr: "新建跨江大桥主桥今日顺利合龙 现场施工人员完成最后一段钢箱梁吊装 全桥长3860米 预计明年通车后两岸车程将缩短40分钟 工程项目负责人接受采访介绍后续桥面铺装安排",
    },
    {
      id: "clickbait_fake",
      enTitle: "Static Rumor Clip",
      zhTitle: "静态拼图谣言",
      enSub: "Static slide · Mismatched OCR",
      zhSub: "静态配图 · 标题夸大与画面脱节",
      kind: "static_slide",
      title: "紧急扩散！明天起全国所有高速公路永久取消免费通行政策？真相太惊人了！",
      ocr: "大家快看 转发给家人 关注我每天分享生活小妙招 记得点赞收藏评论区告诉我你的看法",
    },
    {
      id: "grayzone_flip",
      enTitle: "Gray-Zone Rescue",
      zhTitle: "灰区纠偏样例",
      enSub: "s_raw in [0.40,0.60] · Flipped by v2",
      zhSub: "原式落入灰区 · 残差反转结果",
      kind: "semi_static",
      title: "网传某市明日起全面停水三天，市民连夜抢购矿泉水超市货架被清空",
      ocr: "今天晚上去超市看到的 货架空了一大半 网传某市明日起全面停水 大家赶紧多备点水 也不知道是不是真的 转发给家人看看",
    },
  ];

  // Deterministic procedural 64x96 grayscale frame generator for built-in examples
  function synthesizeFrames(kind, count) {
    const W = 64, H = 96;
    const frames = [];
    for (let k = 0; k < count; k++) {
      const buf = new Uint8Array(W * H);
      const t = k / Math.max(count - 1, 1);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          let v = 128;
          if (kind === "dynamic_news") {
            // Multiple distinct camera cuts & moving shapes -> low principal (~0.25-0.35)
            const shot = Math.floor((k * 4) / count);
            if (shot === 0) {
              v = 40 + 180 * ((x + k * 7) % 32 < 16 ? 0.8 : 0.2) * (y < 60 ? 1 : 0.35);
            } else if (shot === 1) {
              const dx = x - (16 + k * 3), dy = y - 44;
              v = dx * dx + dy * dy < 320 ? 225 : 30 + (y * 2) % 120;
            } else if (shot === 2) {
              v = 110 + 95 * Math.sin((x + k * 9) * 0.22) * Math.cos((y - k * 5) * 0.14);
            } else {
              v = y > 72 ? 235 : 50 + 160 * Math.abs(Math.sin((x - y + k * 11) * 0.12));
            }
          } else if (kind === "field_camera") {
            // Panning bridge/skyline with moving elements -> moderate-low principal
            const pan = k * 8;
            const horizon = 46 + Math.round(10 * Math.sin(t * 5.2));
            if (y < horizon) {
              v = 190 - y * 1.4 + 35 * Math.sin((x + pan) * 0.18);
            } else {
              const pillar = ((x + pan) % 24) < 5 ? 230 : 45;
              const water = 95 + 65 * Math.cos((x * 0.3 - k * 1.3) + y * 0.2);
              v = y < horizon + 20 ? pillar : water;
            }
            if (k % 3 === 1 && x > 10 && x < 54 && y > 18 && y < 74) v = 255 - v;
          } else if (kind === "static_slide") {
            // Almost static photo with tiny Ken-Burns / subtitle flicker -> very high principal (>0.92)
            const bg = 45 + 150 * Math.exp(-(((x - 32) ** 2) / 380 + ((y - 38) ** 2) / 520));
            const banner = (y > 68 && y < 86 && x > 6 && x < 58) ? 235 : bg;
            const flicker = (y > 86 && (x + k * 2) % 9 < 2) ? 35 : 0;
            v = banner + flicker;
          } else {
            // Semi-static fixed handheld supermarket aisle with mild camera shake (~0.66 principal)
            const shelf = ((y % 18) < 4) ? 210 : (55 + ((x * 3) % 70));
            const person = (x > 18 + Math.round(14 * Math.sin(t * 4.5)) && x < 42 + Math.round(14 * Math.sin(t * 4.5)) && y > 32 && y < 84) ? 225 : shelf;
            v = person + 12 * Math.cos(k * 0.9 + y * 0.12);
          }
          buf[y * W + x] = Math.max(0, Math.min(255, Math.round(v)));
        }
      }
      frames.push(buf);
    }
    return frames;
  }

  function paintGrayFrameToCanvas(canvas, gray, w = 64, h = 96) {
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const v = gray[i];
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  // ---------- Sample real uploaded HTML5 video ----------
  async function sampleUploadedVideo(videoEl, maxFrames) {
    const W = 64, H = 96;
    const off = document.createElement("canvas");
    off.width = W;
    off.height = H;
    const ctx = off.getContext("2d", { willReadFrequently: true });

    if (videoEl.readyState < 1) {
      await new Promise((resolve, reject) => {
        videoEl.onloadedmetadata = resolve;
        videoEl.onerror = () => reject(new Error("Video decode error"));
      });
    }

    const duration = Number.isFinite(videoEl.duration) && videoEl.duration > 0 ? Math.min(videoEl.duration, 45) : 5;
    const count = Math.max(4, Math.min(maxFrames, Math.floor(duration * 2) + 4));
    const frames = [];

    for (let i = 0; i < count; i++) {
      const targetTime = Math.min(duration - 0.02, (duration * i) / Math.max(count - 1, 1));
      await new Promise((resolve) => {
        const onSeeked = () => {
          videoEl.removeEventListener("seeked", onSeeked);
          resolve();
        };
        videoEl.addEventListener("seeked", onSeeked);
        videoEl.currentTime = Math.max(0, targetTime);
        setTimeout(resolve, 450);
      });
      ctx.drawImage(videoEl, 0, 0, W, H);
      const rgba = ctx.getImageData(0, 0, W, H).data;
      const gray = new Uint8Array(W * H);
      for (let p = 0; p < W * H; p++) {
        gray[p] = Math.round(0.299 * rgba[p * 4] + 0.587 * rgba[p * 4 + 1] + 0.114 * rgba[p * 4 + 2]);
      }
      frames.push(gray);
    }
    return frames;
  }

  // ---------- UI & State ----------
  const $ = (id) => document.getElementById(id);
  let lang = "en";
  let activeExample = null;
  let uploadedUrl = null;
  let cachedFrames = null;
  let cachedSpectrum = null;
  let latestResult = null;
  let lastDecodeMs = 0;
  let demoAnimTimer = null;

  const I18N = {
    en: {
      localeBtn: "中文",
      mainTitle: "FakeSV Without Neural Nets",
      taglineText: "Can 96 lines of Python detect fake short videos?",
      linkReadme: "GitHub / README",
      linkBench: "Benchmarks",
      linkCode: "detector.py (96 lines)",
      runsLabel: "Runs in your browser",
      tag1: "Zero Neural Nets",
      tag2: "4.3 KB · 27 Floats",
      tag3: "Title + OCR + Video",
      tag4: "73.06% Official Test",
      inputHeading: "Input video",
      uploadLabel: "Upload",
      placeholderText: "Drop or upload an MP4/WebM clip, or pick an example below",
      textHeading: "Publish-time text (Title & Screen OCR)",
      titleLabel: "Video title",
      ocrLabel: "Extracted screen OCR",
      modeLabel: "Mode",
      decodeModeLabel: "Sampling",
      modeV2: "Formula-Lite v2 (96 lines)",
      modeRaw: "Pure Math Formula",
      modeCompare: "Compare Both",
      sampleHeading: "Built-in synthetic examples (click to test)",
      runLabel: "Run Detection",
      limitLabel: "Residual clamp limit (LIMIT)",
      limitNote: "Updates verdict, score gauge, and JSON instantly. At 0.00 it runs the pure parameter-free formula; at 0.10 it matches frozen detector.py.",
      vizHeading: "Visualization",
      framesChkLabel: "Frames",
      termsChkLabel: "8 Terms",
      vizHint: "Results will appear here",
      lblFinal: "Final score_real",
      lblFormula: "Pure formula",
      lblDelta: "Residual Δ",
      lblZone: "Decision zone",
      framesTitle: "Sampled 64×96 grayscale frames & Gram spectrum",
      termsTitle: "8 Core Formula Terms (relation × texture)",
      latencyHeading: "Latency",
      jsonHeading: "Result (JSON)",
      detailsSummary: "27-dim bounded ridge residual breakdown",
      thFeat: "Feature",
      thVal: "Value",
      thLinear: "w·x",
      thQuad: "w·x²",
      thTotal: "Sum",
      footerPrivacy: "Videos stay on your device. Exact detector.py mathematics runs natively in your browser with zero neural networks and zero model downloads.",
      footHow: "How it works",
      footSource: "96-line Python source",
      footRef: "UI inspired by OCR Without Neural Nets",
      realWord: "REAL · 真",
      fakeWord: "FAKE · 假",
      zoneGray: "Gray [0.40, 0.60]",
      zoneSafe: "Formula locked",
      zoneFlipped: "Flipped by v2!",
      readyMsg: "Choose an example or upload a video to run on this device",
    },
    zh: {
      localeBtn: "EN",
      mainTitle: "FakeSV 无神经网络短视频检测",
      taglineText: "96 行 Python 代码，零神经网络，能检测虚假短视频吗？",
      linkReadme: "项目说明",
      linkBench: "基准评测",
      linkCode: "detector.py (96行)",
      runsLabel: "本地浏览器直接运行",
      tag1: "零神经网络",
      tag2: "4.3 KB · 27 常数",
      tag3: "标题 + OCR + 视频",
      tag4: "官方测试 73.06%",
      inputHeading: "输入视频",
      uploadLabel: "上传视频",
      placeholderText: "拖放或上传本地 MP4/WebM 视频，或点击下方内置示例",
      textHeading: "发布期文本（标题与屏幕 OCR）",
      titleLabel: "视频标题",
      ocrLabel: "已提取的屏幕文字（OCR）",
      modeLabel: "检测模式",
      decodeModeLabel: "采样帧数",
      modeV2: "轻量公式 v2（96 行）",
      modeRaw: "原纯数学公式",
      modeCompare: "双模式对比",
      sampleHeading: "内置合成示例（点击即测，无版权风险）",
      runLabel: "运行检测",
      limitLabel: "残差限幅阈值（LIMIT）",
      limitNote: "拖动滑块可实时重算判定、仪表条与 JSON，无需重新解码视频。设为 0.00 即原纯公式；设为 0.10 即冻结版 detector.py。",
      vizHeading: "白盒可视化诊断",
      framesChkLabel: "采样帧",
      termsChkLabel: "8 项公式量",
      vizHint: "运行后在这里查看白盒评分与可视化结果",
      lblFinal: "最终真度分",
      lblFormula: "原公式分数",
      lblDelta: "残差微调 Δ",
      lblZone: "判定区间",
      framesTitle: "采样 64×96 灰度帧与格拉姆特征值谱",
      termsTitle: "核心 8 项数学量（relation × texture）",
      latencyHeading: "运行耗时",
      jsonHeading: "结果（JSON）",
      detailsSummary: "27 维有界岭回归残差逐项贡献明细",
      thFeat: "特征项",
      thVal: "特征值",
      thLinear: "一次项 w·x",
      thQuad: "二次项 w·x²",
      thTotal: "合计",
      footerPrivacy: "视频与文本全程留在本地浏览器。完整复刻 detector.py 的数学公式与特征值谱计算，零神经网络、零模型下载。",
      footHow: "原理解析",
      footSource: "96 行 Python 源码",
      footRef: "界面参考 OCR Without Neural Nets",
      realWord: "真新闻 · REAL",
      fakeWord: "假新闻 · FAKE",
      zoneGray: "灰区 [0.40, 0.60]",
      zoneSafe: "公式锁定区",
      zoneFlipped: "残差成功翻转",
      readyMsg: "请选择下方示例或上传本地视频，在本机浏览器运行",
    },
  };

  function tr(key) {
    return I18N[lang][key];
  }

  function applyLocale() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    $("locale").textContent = tr("localeBtn");
    const ids = [
      "mainTitle", "taglineText", "linkReadme", "linkBench", "linkCode",
      "runsLabel", "tag1", "tag2", "tag3", "tag4", "inputHeading", "uploadLabel",
      "placeholderText", "textHeading", "titleLabel", "ocrLabel", "modeLabel",
      "decodeModeLabel", "modeV2", "modeRaw", "modeCompare", "runLabel",
      "limitLabel", "limitNote", "vizHeading", "framesChkLabel", "termsChkLabel",
      "vizHint", "lblFinal", "lblFormula", "lblDelta", "lblZone", "framesTitle",
      "termsTitle", "latencyHeading", "jsonHeading", "detailsSummary",
      "thFeat", "thVal", "thLinear", "thQuad", "thTotal", "footerPrivacy",
      "footHow", "footSource", "footRef",
    ];
    for (const id of ids) {
      const el = $(id);
      if (el) el.textContent = tr(id);
    }
    $("sampleHeading").querySelector("span").textContent = tr("sampleHeading");
    $("linkReadme").href = lang === "zh"
      ? "https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets/blob/main/README.zh-CN.md"
      : "https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets";
    $("footHow").href = lang === "zh"
      ? "https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets/blob/main/README.zh-CN.md#工作原理"
      : "https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets#how-it-works";
    renderExamples();
    if (latestResult) renderOutput();
    else $("statusBox").textContent = tr("readyMsg");
  }

  function updateCharCounts() {
    const t = $("titleInput").value || "";
    const o = $("ocrInput").value || "";
    let a = 0, b = 0;
    for (let i = 0; i < t.length; i++) if (isCJK(t[i])) a++;
    for (let i = 0; i < o.length; i++) if (isCJK(o[i])) b++;
    $("charCounts").textContent = `${a} / ${b} CJK`;
  }

  function stopDemoAnim() {
    if (demoAnimTimer) {
      clearInterval(demoAnimTimer);
      demoAnimTimer = null;
    }
  }

  function showSyntheticPreview(frames, titleBadge) {
    stopDemoAnim();
    $("videoEl").hidden = true;
    $("videoPlaceholder").hidden = true;
    const canvas = $("demoCanvas");
    canvas.hidden = false;
    let idx = 0;
    const drawFrame = () => {
      const ctx = canvas.getContext("2d");
      const tmp = document.createElement("canvas");
      paintGrayFrameToCanvas(tmp, frames[idx], 64, 96);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      const drawW = 148, drawH = 222;
      const ox = Math.round((canvas.width - drawW) / 2);
      const oy = Math.round((canvas.height - drawH) / 2);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(tmp, ox, oy, drawW, drawH);
      ctx.fillStyle = "rgba(15,23,42,0.78)";
      ctx.fillRect(10, 10, 178, 24);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "600 12px system-ui, sans-serif";
      ctx.fillText(`${titleBadge} · #${idx + 1}/${frames.length}`, 18, 26);
      idx = (idx + 1) % frames.length;
    };
    drawFrame();
    demoAnimTimer = setInterval(drawFrame, 420);
  }

  function renderExamples() {
    const box = $("samples");
    box.replaceChildren();
    for (const ex of EXAMPLES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample";
      btn.setAttribute("aria-pressed", String(activeExample && activeExample.id === ex.id));
      const thumb = document.createElement("canvas");
      const previewFrames = synthesizeFrames(ex.kind, 6);
      paintGrayFrameToCanvas(thumb, previewFrames[2], 64, 96);
      const info = document.createElement("div");
      info.className = "s-info";
      const tEl = document.createElement("span");
      tEl.className = "s-title";
      tEl.textContent = lang === "zh" ? ex.zhTitle : ex.enTitle;
      const sEl = document.createElement("span");
      sEl.className = "s-sub";
      sEl.textContent = lang === "zh" ? ex.zhSub : ex.enSub;
      info.append(tEl, sEl);
      btn.append(thumb, info);
      btn.addEventListener("click", () => selectExample(ex));
      box.appendChild(btn);
    }
  }

  async function selectExample(ex) {
    activeExample = ex;
    if (uploadedUrl) {
      URL.revokeObjectURL(uploadedUrl);
      uploadedUrl = null;
    }
    $("titleInput").value = ex.title;
    $("ocrInput").value = ex.ocr;
    updateCharCounts();
    renderExamples();

    const budget = Number($("frameBudget").value);
    const t0 = performance.now();
    cachedFrames = synthesizeFrames(ex.kind, budget);
    cachedSpectrum = computeSpectrumFromFrames(cachedFrames);
    lastDecodeMs = performance.now() - t0;

    showSyntheticPreview(cachedFrames, lang === "zh" ? ex.zhTitle : ex.enTitle);
    runScoringOnly();
  }

  function getSelectedMode() {
    const checked = document.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : "v2";
  }

  function currentLimit() {
    if (getSelectedMode() === "raw") return 0;
    return Number($("limitSlider").value);
  }

  function syntaxHighlight(obj) {
    const raw = JSON.stringify(obj, null, 2);
    return raw.replace(
      /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)/g,
      (m) => {
        let cls = "jn";
        if (/^"/.test(m)) cls = /:$/.test(m) ? "jk" : "js";
        else if (/true|false|null/.test(m)) cls = "jb";
        return `<span class="${cls}">${m}</span>`;
      }
    );
  }

  function runScoringOnly() {
    if (!cachedSpectrum) {
      cachedSpectrum = { principal: 0.5, eigs: [1], partial: true };
      cachedFrames = [];
    }
    const t0 = performance.now();
    const limit = currentLimit();
    const res = classify($("titleInput").value, $("ocrInput").value, cachedSpectrum.principal, limit);
    const scoreMs = performance.now() - t0;

    latestResult = {
      ...res,
      partial_decode: cachedSpectrum.partial,
      _timing: { decodeMs: lastDecodeMs, scoreMs, frameCount: cachedFrames ? cachedFrames.length : 0 },
    };
    renderOutput();
  }

  async function runFullDetection() {
    const budget = Number($("frameBudget").value);
    const t0 = performance.now();
    if (uploadedUrl) {
      $("statusBox").textContent = lang === "zh" ? "正在浏览器本地解码视频帧..." : "Sampling video frames locally...";
      cachedFrames = await sampleUploadedVideo($("videoEl"), budget);
      cachedSpectrum = computeSpectrumFromFrames(cachedFrames);
      lastDecodeMs = performance.now() - t0;
    } else if (activeExample) {
      cachedFrames = synthesizeFrames(activeExample.kind, budget);
      cachedSpectrum = computeSpectrumFromFrames(cachedFrames);
      lastDecodeMs = performance.now() - t0;
      showSyntheticPreview(cachedFrames, lang === "zh" ? activeExample.zhTitle : activeExample.enTitle);
    } else {
      cachedFrames = [];
      cachedSpectrum = { principal: 0.5, eigs: [1], partial: true };
      lastDecodeMs = 0;
    }
    runScoringOnly();
  }

  function renderOutput() {
    if (!latestResult) return;
    const r = latestResult;
    $("vizWaiting").hidden = true;
    $("vizContent").hidden = false;
    $("vizTools").hidden = false;
    $("copyBtn").disabled = false;
    $("downloadBtn").disabled = false;

    const isReal = r.label === "真";
    const badge = $("verdictBadge");
    badge.className = "verdict-badge " + (isReal ? "real" : "fake");
    badge.textContent = isReal ? tr("realWord") : tr("fakeWord");

    $("valFinal").textContent = r.score_real.toFixed(4);
    $("valFormula").textContent = r.formula.toFixed(4);
    $("valDelta").textContent = (r.correction >= 0 ? "+" : "") + r.correction.toFixed(4);
    $("valDelta").className = r.correction > 1e-6 ? "pos" : (r.correction < -1e-6 ? "neg" : "");

    const rawReal = r.formula > 0.5;
    const flipped = rawReal !== isReal;
    const inGray = r.formula >= 0.40 && r.formula <= 0.60;
    $("valZone").textContent = flipped ? tr("zoneFlipped") : (inGray ? tr("zoneGray") : tr("zoneSafe"));
    $("valZone").style.color = flipped ? "var(--accent)" : "";

    // Gauge positions
    const pRaw = Math.max(0, Math.min(100, r.formula * 100));
    const pFin = Math.max(0, Math.min(100, r.score_real * 100));
    $("dotRaw").style.left = pRaw + "%";
    $("dotFinal").style.left = pFin + "%";
    const shift = $("gaugeShift");
    shift.style.left = Math.min(pRaw, pFin) + "%";
    shift.style.width = Math.max(0.5, Math.abs(pFin - pRaw)) + "%";

    // Frames strip + spectrum
    $("framesBlock").hidden = !$("toggleFrames").checked;
    $("principalPill").textContent = `principal = ${r.terms.principal.toFixed(4)}`;
    const strip = $("filmstrip");
    strip.replaceChildren();
    if (cachedFrames && cachedFrames.length) {
      const showN = Math.min(8, cachedFrames.length);
      for (let i = 0; i < showN; i++) {
        const idx = Math.floor((i * cachedFrames.length) / showN);
        const c = document.createElement("canvas");
        paintGrayFrameToCanvas(c, cachedFrames[idx], 64, 96);
        strip.appendChild(c);
      }
    }
    const eigs = (cachedSpectrum && cachedSpectrum.eigs) || [1];
    const e0 = (eigs[0] || 0) * 100;
    const e1 = (eigs[1] || 0) * 100;
    const er = Math.max(0, 100 - e0 - e1);
    $("eigBars").innerHTML = `
      <span>λ₁ ${e0.toFixed(1)}%</span>
      <div class="eig-track">
        <div class="eig-seg-0" style="width:${e0}%"></div>
        <div class="eig-seg-1" style="width:${e1}%"></div>
        <div class="eig-seg-rest" style="width:${er}%"></div>
      </div>
      <span>λ₂ ${e1.toFixed(1)}%</span>
    `;

    // 8 Core Formula Terms
    $("termsBlock").hidden = !$("toggleTerms").checked;
    $("relTexPill").textContent = `rel ${r._meta.relation.toFixed(3)} × tex ${r._meta.texture.toFixed(3)}`;
    const grid = $("termsGrid");
    grid.replaceChildren();
    const termOrder = [
      ["cov2", false], ["tdiv", true],
      ["nov4", false], ["tgini", true],
      ["earlymass", false], ["tedge_eff", true],
      ["head", false], ["principal", true],
    ];
    for (const [key, isTex] of termOrder) {
      const val = r.terms[key];
      const row = document.createElement("div");
      row.className = "term-row";
      row.innerHTML = `
        <div class="term-top"><code>${key}</code><span>${val.toFixed(4)}</span></div>
        <div class="term-bar ${isTex ? "tex" : ""}"><i style="width:${Math.max(2, Math.min(100, val * 100))}%"></i></div>
      `;
      grid.appendChild(row);
    }

    // Latency box
    const tm = r._timing;
    if (lang === "zh") {
      $("statusBox").textContent =
        `特征与打分 ${tm.scoreMs.toFixed(2)} ms · 采样 ${tm.frameCount} 帧耗时 ${tm.decodeMs.toFixed(1)} ms · principal = ${r.terms.principal.toFixed(3)}`;
    } else {
      $("statusBox").textContent =
        `Scoring ${tm.scoreMs.toFixed(2)} ms · Video sampling (${tm.frameCount} frames) ${tm.decodeMs.toFixed(1)} ms · principal = ${r.terms.principal.toFixed(3)}`;
    }

    // JSON matching detector.py CLI schema
    const publicJson = {
      label: r.label,
      score_real: Number(r.score_real.toFixed(6)),
      formula: Number(r.formula.toFixed(6)),
      correction: Number(r.correction.toFixed(6)),
      confidence: Number(r.confidence.toFixed(6)),
      terms: Object.fromEntries(Object.entries(r.terms).map(([k, v]) => [k, Number(v.toFixed(6))])),
      partial_decode: r.partial_decode,
    };
    $("jsonOut").innerHTML = syntaxHighlight(publicJson);
    $("jsonOut").dataset.raw = JSON.stringify(publicJson, null, 2);

    // 27-dim residual contribution table
    const tbody = $("contribBody");
    tbody.replaceChildren();
    for (const row of r._meta.contribs) {
      const trEl = document.createElement("tr");
      const cls = row.sum > 0 ? "pos" : (row.sum < 0 ? "neg" : "");
      trEl.innerHTML = `
        <td>${row.name}</td>
        <td>${row.val.toFixed(4)}</td>
        <td>${row.lin >= 0 ? "+" : ""}${row.lin.toFixed(4)}</td>
        <td>${row.name === "intercept" ? "—" : (row.quad >= 0 ? "+" : "") + row.quad.toFixed(4)}</td>
        <td class="${cls}">${row.sum >= 0 ? "+" : ""}${row.sum.toFixed(4)}</td>
      `;
      tbody.appendChild(trEl);
    }
  }

  function handleUploadedFile(file) {
    if (!file) return;
    stopDemoAnim();
    activeExample = null;
    renderExamples();
    if (uploadedUrl) URL.revokeObjectURL(uploadedUrl);
    uploadedUrl = URL.createObjectURL(file);
    $("demoCanvas").hidden = true;
    $("videoPlaceholder").hidden = true;
    const v = $("videoEl");
    v.src = uploadedUrl;
    v.hidden = false;
    cachedFrames = null;
    cachedSpectrum = null;
    $("statusBox").textContent = lang === "zh"
      ? `已加载本地视频：${file.name}，点击“运行检测”即可在浏览器采样分析`
      : `Loaded local video: ${file.name}. Click "Run Detection" to analyze on this device.`;
  }

  // ---------- Event wiring ----------
  $("locale").addEventListener("click", () => {
    lang = lang === "en" ? "zh" : "en";
    applyLocale();
  });

  $("uploadBtn").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => handleUploadedFile(e.target.files[0]));

  $("clearBtn").addEventListener("click", () => {
    stopDemoAnim();
    activeExample = null;
    if (uploadedUrl) { URL.revokeObjectURL(uploadedUrl); uploadedUrl = null; }
    $("videoEl").removeAttribute("src");
    $("videoEl").hidden = true;
    $("demoCanvas").hidden = true;
    $("videoPlaceholder").hidden = false;
    $("titleInput").value = "";
    $("ocrInput").value = "";
    updateCharCounts();
    cachedFrames = null;
    cachedSpectrum = null;
    latestResult = null;
    $("vizWaiting").hidden = false;
    $("vizContent").hidden = true;
    $("vizTools").hidden = true;
    $("jsonOut").textContent = "{ }";
    $("copyBtn").disabled = true;
    $("downloadBtn").disabled = true;
    $("contribBody").replaceChildren();
    renderExamples();
    $("statusBox").textContent = tr("readyMsg");
  });

  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleUploadedFile(e.dataTransfer.files[0]);
  });

  $("titleInput").addEventListener("input", () => { updateCharCounts(); if (latestResult) runScoringOnly(); });
  $("ocrInput").addEventListener("input", () => { updateCharCounts(); if (latestResult) runScoringOnly(); });

  $("limitSlider").addEventListener("input", () => {
    $("limitValue").textContent = Number($("limitSlider").value).toFixed(2);
    if (latestResult) runScoringOnly();
  });

  document.querySelectorAll('input[name="mode"]').forEach((el) => {
    el.addEventListener("change", () => {
      const isRaw = getSelectedMode() === "raw";
      $("limitSlider").disabled = isRaw;
      $("limitValue").textContent = isRaw ? "0.00" : Number($("limitSlider").value).toFixed(2);
      if (latestResult) runScoringOnly();
    });
  });

  $("toggleFrames").addEventListener("change", () => { if (latestResult) renderOutput(); });
  $("toggleTerms").addEventListener("change", () => { if (latestResult) renderOutput(); });
  $("runBtn").addEventListener("click", () => runFullDetection());

  $("copyBtn").addEventListener("click", async () => {
    const raw = $("jsonOut").dataset.raw || "";
    if (!raw) return;
    try { await navigator.clipboard.writeText(raw); } catch (_) {}
  });

  $("downloadBtn").addEventListener("click", () => {
    const raw = $("jsonOut").dataset.raw || "";
    if (!raw) return;
    const blob = new Blob([raw], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "fakesv_result.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // Check URL query ?lang=zh for direct Chinese screenshot / deep link
  const params = new URLSearchParams(window.location.search);
  if (params.get("lang") === "zh") lang = "zh";

  applyLocale();
  // Auto-load the first example on startup so the demo is immediately alive
  selectExample(EXAMPLES[0]);
})();
