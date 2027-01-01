/* Fake News Detection Without Neural Nets — Real-Video Client-Side Demo (exact detector.py port) */
(function () {
  "use strict";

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

  // ---------- Exact detector.py mathematical core ----------
  function isCJK(ch) {
    const code = ch.charCodeAt(0);
    return code >= 0x3400 && code <= 0x9fff;
  }

  function tokens(s) {
    const norm = (s || "").normalize("NFKC");
    let out = "";
    for (let i = 0; i < norm.length; i++) if (isCJK(norm[i])) out += norm[i];
    return out;
  }

  function terms(title, ocr, principal) {
    const t = tokens(title), o = tokens(ocr);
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
    if (C.size && D.size) for (const g of D) if (!C.has(g)) dMinusC++;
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
    for (let i = 0; i < t.length; i++) charCounter.set(t[i], (charCounter.get(t[i]) || 0) + 1);
    const counts = Array.from(charCounter.values()).sort((a, b) => a - b);
    const n = t.length, v = counts.length;
    const div = n ? v / n : 0.5;

    let gini = 0.5;
    if (n) {
      let gsum = 0;
      for (let i = 0; i < v; i++) gsum += (2 * i - v + 1) * counts[i];
      gini = gsum / (v * n);
    }

    const deg = new Map();
    for (const edge of A) {
      for (let k = 0; k < edge.length; k++) deg.set(edge[k], (deg.get(edge[k]) || 0) + 1);
    }
    let eff = 0.5;
    if (deg.size) {
      let s1 = 0, s2 = 0;
      for (const val of deg.values()) { s1 += val; s2 += val * val; }
      eff = (s1 * s1) / (v * s2);
    }
    return { cov2: cov, nov4: nov, earlymass: early, head, tdiv: div, tgini: gini, tedge_eff: eff, principal };
  }

  function ratio(a, b) { return a + b ? a / (a + b) : 0.5; }
  function harmonic(a, b) { return a + b ? (2 * a * b) / (a + b) : 0.0; }
  function odds(a, b) { return ratio(a * (1 - b), b * (1 - a)); }

  function value(f) {
    const relation = Math.sqrt(harmonic(f.cov2, f.nov4) * ratio(f.earlymass, f.head));
    const titleScore = odds(f.tdiv, f.tgini);
    const texture = harmonic(titleScore, odds(f.tedge_eff, f.principal));
    return { raw: Math.round(relation * texture * 1e12) / 1e12, relation, titleScore, texture };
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
    const { raw, relation, titleScore, texture } = value(f);
    const t = title || "", o = ocr || "";
    let a = 0, b = 0;
    for (let i = 0; i < t.length; i++) if (isCJK(t[i])) a++;
    for (let i = 0; i < o.length; i++) if (isCJK(o[i])) b++;

    const x = [
      f.cov2, f.nov4, f.earlymass, f.head,
      f.tdiv, f.tgini, f.tedge_eff, f.principal,
      a / (a + 20), b / (b + 50), Math.min(a, b) / Math.max(a, b, 1),
      countDigits(t) / Math.max(t.length, 1), countDigits(o) / Math.max(o.length, 1),
    ];
    const z = [1, ...x, ...x.map((v) => v * v)];
    let residual = 0;
    for (let i = 0; i < WEIGHTS.length; i++) residual += WEIGHTS[i] * z[i];

    const clamped = Math.max(-limit, Math.min(limit, residual));
    const score = Math.max(0, Math.min(1, raw + clamped));
    return {
      label: score > 0.5 ? "真" : "假",
      score_real: score,
      formula: raw,
      correction: score - raw,
      confidence: 0.5 + Math.abs(score - 0.5),
      terms: f,
      _meta: { relation, titleScore, texture },
    };
  }

  function computeSpectrumFromFrames(grayFrames) {
    const K = grayFrames.length;
    if (K < 3) return { principal: 0.5, partial: true };
    const D = grayFrames[0].length;
    const X = new Array(K);
    for (let k = 0; k < K; k++) {
      const src = grayFrames[k], row = new Float64Array(D);
      let mean = 0;
      for (let j = 0; j < D; j++) mean += src[j];
      mean /= D * 255.0;
      for (let j = 0; j < D; j++) row[j] = src[j] / 255.0 - mean;
      X[k] = row;
    }
    const G = Array.from({ length: K }, () => new Float64Array(K));
    for (let i = 0; i < K; i++) {
      for (let j = i; j < K; j++) {
        let dot = 0;
        const xi = X[i], xj = X[j];
        for (let d = 0; d < D; d++) dot += xi[d] * xj[d];
        G[i][j] = G[j][i] = dot;
      }
    }
    for (let sweep = 0; sweep < 50; sweep++) {
      let maxOff = 0;
      for (let p = 0; p < K - 1; p++) {
        for (let q = p + 1; q < K; q++) {
          const apq = G[p][q];
          if (Math.abs(apq) > maxOff) maxOff = Math.abs(apq);
          if (Math.abs(apq) < 1e-13) continue;
          const app = G[p][p], aqq = G[q][q];
          const tau = (aqq - app) / (2 * apq);
          const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
          const c = 1 / Math.sqrt(1 + t * t), s = t * c;
          G[p][p] = app - t * apq; G[q][q] = aqq + t * apq; G[p][q] = G[q][p] = 0;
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
    return { principal: total > 1e-12 ? eigs[0] / total : 0.5, partial: false };
  }

  // ---------- 3 Real FakeSV Training-Split Videos ----------
  const EXAMPLES = [
    {
      id: "real_news",
      videoUrl: "./examples/real_news.mp4",
      badgeType: "real",
      zhTag: "真实新闻", enTag: "Real News",
      zhName: "新闻快讯实拍", enName: "News Bulletin",
      zhDesc: "多镜头实拍 · 图文一致", enDesc: "Multi-shot · Aligned text",
      title: "朴槿惠新冠检测呈阴性 仍将住院隔离",
      ocr: "朴槿惠新冠检测呈阴性 仍将住院隔离 \t据韩国《中央日报》\t20日 最新消息,韩国前总统 朴槿惠新冠病毒检测 结果呈阴性 灯 司 \t鉴于曾密切接触新冠患者 朴槿惠今天下午将 被安排入住首尔圣母医院\tUT\tLOT. NO 地地超餐\t20\tEXPDt:\tLOTNo \t并接受一段时间的 隔离观察",
    },
    {
      id: "fake_rumor",
      videoUrl: "./examples/fake_rumor.mp4",
      badgeType: "fake",
      zhTag: "典型谣言", enTag: "Fake Rumor",
      zhName: "外星文明谣言", enName: "Alien Rumor",
      zhDesc: "画面偏静 · 标题脱节", enDesc: "Static visuals · Mismatched",
      title: "要不要主动和外星人接触？霍金曾经警告过人类#涨知识 #不限流 #宇宙 #天文 @抖音小助手",
      ocr: "100 多颗恒星 凭空消失 是自然消失 还是和外星文明有关? 这背后究竟隐藏着什么",
    },
    {
      id: "borderline_flip",
      videoUrl: "./examples/borderline_flip.mp4",
      badgeType: "gray",
      zhTag: "边界难例", enTag: "Borderline",
      zhName: "飓风移花接木", enName: "Storm Rumor",
      zhDesc: "公式摇摆 · 残差纠偏", enDesc: "Gray zone · Residual flip",
      title: "美国加油(ง •̀_•́)ง",
      ocr: "美国佛罗里达州 的凤风太壮观了 加油美国 \t加油美国 小 关注热点事件\tO 台风黄蜂",
    },
  ];

  function paintGrayFrameToCanvas(canvas, gray, w = 64, h = 96) {
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const v = gray[i];
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  // Sample real video frames using a hidden offscreen <video> so the visible player never glitches
  async function sampleVideoFromUrl(url, maxFrames = 16) {
    const W = 64, H = 96;
    const probe = document.createElement("video");
    probe.muted = true;
    probe.playsInline = true;
    probe.preload = "auto";
    probe.crossOrigin = "anonymous";
    probe.src = url;

    await new Promise((resolve, reject) => {
      const onLoaded = () => { cleanup(); resolve(); };
      const onErr = () => { cleanup(); reject(new Error("Video load error")); };
      const cleanup = () => {
        probe.removeEventListener("loadeddata", onLoaded);
        probe.removeEventListener("error", onErr);
      };
      probe.addEventListener("loadeddata", onLoaded);
      probe.addEventListener("error", onErr);
      probe.load();
    });

    const duration = Number.isFinite(probe.duration) && probe.duration > 0 ? Math.min(probe.duration, 45) : 4;
    const count = Math.max(4, Math.min(maxFrames, Math.floor(duration * 2) + 4));
    const off = document.createElement("canvas");
    off.width = W; off.height = H;
    const ctx = off.getContext("2d", { willReadFrequently: true });
    const frames = [];

    for (let i = 0; i < count; i++) {
      const targetTime = Math.min(Math.max(0, duration - 0.05), (duration * i) / Math.max(count - 1, 1));
      await new Promise((resolve) => {
        let done = false;
        const finish = () => { if (!done) { done = true; probe.removeEventListener("seeked", finish); resolve(); } };
        probe.addEventListener("seeked", finish);
        probe.currentTime = targetTime;
        setTimeout(finish, 350);
      });
      ctx.drawImage(probe, 0, 0, W, H);
      const rgba = ctx.getImageData(0, 0, W, H).data;
      const gray = new Uint8Array(W * H);
      for (let p = 0; p < W * H; p++) {
        gray[p] = Math.round(0.299 * rgba[p * 4] + 0.587 * rgba[p * 4 + 1] + 0.114 * rgba[p * 4 + 2]);
      }
      frames.push(gray);
    }
    probe.removeAttribute("src");
    probe.load();
    return frames;
  }

  // ---------- I18N (default Chinese, instant switch to EN) ----------
  const $ = (id) => document.getElementById(id);
  let lang = "zh";
  let activeExample = null;
  let currentVideoUrl = null;
  let uploadedBlobUrl = null;
  let cachedFrames = null;
  let cachedSpectrum = null;
  let latestResult = null;
  let lastDecodeMs = 0;
  let runSeq = 0;

  const T = {
    zh: {
      locale: "EN",
      mainTitle: "不用神经网络的虚假新闻检测",
      taglineText: "仅靠 96 行 Python 代码，零神经网络，在浏览器本地直接运行。",
      linkCode: "96 行源码",
      inputHeading: "1. 输入短视频内容",
      uploadLabel: "上传视频",
      placeholderText: "拖放或上传 MP4/WebM 视频，或点击下方 FakeSV 真实示例",
      titleLabel: "视频标题",
      ocrLabel: "画面字幕 / OCR 文字",
      sampleHeading: "FakeSV 真实短视频示例（点击播放并实时检测）",
      runLabel: "开始检测",
      resultHeading: "2. 检测结果",
      waitingText: "选择左侧示例，或上传视频后点击「开始检测」",
      lblFakeEnd: "更像假新闻 (0%)",
      lblMid: "分界线 (50%)",
      lblRealEnd: "更像真新闻 (100%)",
      whyHeading: "为什么这样判断？（三个核心信号）",
      privacyLine: "视频与文本全程留在本地浏览器，零神经网络、零模型下载。",
      jsonSummary: "查看完整 JSON 输出（与 detector.py 一致）",
      copyLabel: "复制",
      dlLabel: "下载 JSON",
      advSummary: "高级白盒细节（8 项数学量、采样帧与残差调参）",
      limitLabel: "有界残差限幅（LIMIT）",
      limitNote: "0.00 = 仅运行纯数学公式；0.10 = 完整 96 行 detector.py（仅在 [0.40, 0.60] 边界灰区微调）。",
      framesTitle: "采样 64×96 灰度帧",
      termsTitle: "原始 8 项数学量",
      footDoc: "查看完整说明",
      verdictReal: "判定：真新闻",
      verdictFake: "判定：假新闻",
      scoreSub: (s) => `综合真实度得分 ${(s * 100).toFixed(1)}%（> 50% 判真）`,
      noteFlipped: (raw, fin) => `边界灰区纠偏：基础公式分 ${raw.toFixed(2)}（摇摆不定），轻量残差微调至 ${fin.toFixed(2)} 后翻转结论。`,
      noteSafe: (raw, delta) => `基础公式分 ${raw.toFixed(2)}，轻量残差微调 ${delta >= 0 ? "+" : ""}${delta.toFixed(2)}（高置信区由公式直接拍板）。`,
      r1Name: "图文一致度",
      r1Desc: "标题里的关键信息是否真实出现在画面字幕中，且较早点题",
      r2Name: "标题表达规范度",
      r2Desc: "用字是否丰富自然，而非反复堆砌情绪化/煽动性词汇",
      r3Name: "画面实拍动态度",
      r3Desc: "多镜头实拍变化越丰富得分越高；纯静态拼图/录屏得分偏低",
      lvlGood: "较强", lvlWarn: "一般", lvlBad: "偏弱",
      lvlDyn: "实拍动态", lvlMid: "半静态", lvlStatic: "高度静态",
    },
    en: {
      locale: "中文",
      mainTitle: "Fake News Detection Without Neural Nets",
      taglineText: "Just 96 lines of Python—zero neural networks, running locally in your browser.",
      linkCode: "96-line code",
      inputHeading: "1. Short Video Input",
      uploadLabel: "Upload Video",
      placeholderText: "Drop or upload an MP4/WebM clip, or click a real FakeSV example below",
      titleLabel: "Video Title",
      ocrLabel: "On-Screen Text (OCR)",
      sampleHeading: "Real FakeSV Short Video Examples (click to play & detect)",
      runLabel: "Run Detection",
      resultHeading: "2. Detection Result",
      waitingText: "Pick an example on the left, or upload a video and click Run Detection",
      lblFakeEnd: "Likely Fake (0%)",
      lblMid: "Threshold (50%)",
      lblRealEnd: "Likely Real (100%)",
      whyHeading: "Why this verdict? (3 core signals)",
      privacyLine: "Your video stays on your device. Zero neural networks and zero model downloads.",
      jsonSummary: "View full JSON output (matches detector.py CLI)",
      copyLabel: "Copy",
      dlLabel: "Download JSON",
      advSummary: "Advanced white-box details (8 math terms, frames & residual slider)",
      limitLabel: "Bounded residual limit (LIMIT)",
      limitNote: "0.00 = pure parameter-free formula; 0.10 = full 96-line detector.py (adjusts only [0.40, 0.60] gray zone).",
      framesTitle: "Sampled 64×96 grayscale frames",
      termsTitle: "8 raw mathematical terms",
      footDoc: "Read full README",
      verdictReal: "Verdict: Real News",
      verdictFake: "Verdict: Fake News",
      scoreSub: (s) => `Realness score ${(s * 100).toFixed(1)}% (> 50% = Real)`,
      noteFlipped: (raw, fin) => `Gray-zone rescue: base formula gave ${raw.toFixed(2)} (borderline); bounded residual shifted it to ${fin.toFixed(2)} and flipped the verdict.`,
      noteSafe: (raw, delta) => `Base formula ${raw.toFixed(2)}, bounded residual ${delta >= 0 ? "+" : ""}${delta.toFixed(2)} (high-confidence formula verdict locked).`,
      r1Name: "Title–Screen Alignment",
      r1Desc: "Whether title phrases actually appear early in the on-screen text with supporting context",
      r2Name: "Title Linguistic Regularity",
      r2Desc: "Character diversity and balance vs. repetitive sensational phrasing",
      r3Name: "Visual Shot Dynamics",
      r3Desc: "Real multi-shot camera motion scores high; static slideshows score low",
      lvlGood: "Strong", lvlWarn: "Moderate", lvlBad: "Weak",
      lvlDyn: "Dynamic", lvlMid: "Semi-static", lvlStatic: "Static",
    },
  };

  function tr(k) { return T[lang][k]; }

  function applyLocale() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    const textIds = [
      "locale", "mainTitle", "taglineText", "linkCode", "inputHeading", "uploadLabel",
      "placeholderText", "titleLabel", "ocrLabel", "sampleHeading", "runLabel",
      "resultHeading", "waitingText", "lblFakeEnd", "lblMid", "lblRealEnd",
      "whyHeading", "privacyLine", "jsonSummary", "copyLabel", "dlLabel",
      "advSummary", "limitLabel", "limitNote", "framesTitle", "termsTitle", "footDoc",
    ];
    for (const id of textIds) if ($(id)) $(id).textContent = tr(id);
    $("footDoc").href = lang === "zh"
      ? "https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets/blob/main/README.zh-CN.md"
      : "https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets";
    renderExamples();
    if (latestResult) renderOutput();
  }

  function renderExamples() {
    const box = $("samples");
    box.replaceChildren();
    for (const ex of EXAMPLES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.setAttribute("aria-pressed", String(activeExample && activeExample.id === ex.id));
      btn.innerHTML = `
        <span class="sample-tag ${ex.badgeType}">${lang === "zh" ? ex.zhTag : ex.enTag}</span>
        <span class="sample-name">${lang === "zh" ? ex.zhName : ex.enName}</span>
        <span class="sample-desc">${lang === "zh" ? ex.zhDesc : ex.enDesc}</span>
      `;
      btn.addEventListener("click", () => selectExample(ex));
      box.appendChild(btn);
    }
  }

  function applyVideoAspect(w, h) {
    const body = $("inputBody");
    const box = $("videoBox");
    if (!w || !h) {
      body.classList.remove("is-portrait");
      body.classList.add("is-landscape");
      box.style.aspectRatio = "";
      return;
    }
    const isPortrait = h > w * 1.05;
    body.classList.toggle("is-portrait", isPortrait);
    body.classList.toggle("is-landscape", !isPortrait);
    box.style.aspectRatio = `${w} / ${h}`;
  }

  function showVideoUrl(url) {
    currentVideoUrl = url;
    $("videoPlaceholder").hidden = true;
    const v = $("videoEl");
    v.hidden = false;
    v.onloadedmetadata = () => applyVideoAspect(v.videoWidth, v.videoHeight);
    v.src = url;
    v.currentTime = 0;
    v.load();
  }

  async function selectExample(ex) {
    activeExample = ex;
    if (uploadedBlobUrl) { URL.revokeObjectURL(uploadedBlobUrl); uploadedBlobUrl = null; }
    $("titleInput").value = ex.title;
    $("ocrInput").value = ex.ocr;
    renderExamples();
    showVideoUrl(ex.videoUrl);
    await runFullDetection();
  }

  function runScoringOnly() {
    if (!cachedSpectrum) { cachedSpectrum = { principal: 0.5, partial: true }; cachedFrames = []; }
    const t0 = performance.now();
    const limit = Number($("limitSlider").value);
    const res = classify($("titleInput").value, $("ocrInput").value, cachedSpectrum.principal, limit);
    const scoreMs = performance.now() - t0;
    latestResult = { ...res, partial_decode: cachedSpectrum.partial, _ms: { decode: lastDecodeMs, score: scoreMs } };
    renderOutput();
  }

  async function runFullDetection() {
    const seq = ++runSeq;
    const t0 = performance.now();
    if (currentVideoUrl) {
      $("timingPill").textContent = lang === "zh" ? "正在解码视频帧..." : "Decoding video...";
      try {
        const frames = await sampleVideoFromUrl(currentVideoUrl, 16);
        if (seq !== runSeq) return;
        cachedFrames = frames;
        cachedSpectrum = computeSpectrumFromFrames(frames);
        lastDecodeMs = performance.now() - t0;
      } catch (_) {
        if (seq !== runSeq) return;
        cachedFrames = [];
        cachedSpectrum = { principal: 0.5, partial: true };
        lastDecodeMs = performance.now() - t0;
      }
    } else {
      cachedFrames = [];
      cachedSpectrum = { principal: 0.5, partial: true };
      lastDecodeMs = 0;
    }
    runScoringOnly();
  }

  function renderOutput() {
    const r = latestResult;
    if (!r) return;
    $("resultWaiting").hidden = true;
    $("resultBody").hidden = false;
    $("copyBtn").disabled = false;
    $("downloadBtn").disabled = false;

    const isReal = r.label === "真";
    const pct = Math.round(r.score_real * 100);
    const banner = $("verdictBanner");
    banner.className = "verdict-banner " + (isReal ? "real" : "fake");
    $("verdictIcon").textContent = isReal ? "✓" : "✕";
    $("verdictTitle").textContent = isReal ? tr("verdictReal") : tr("verdictFake");
    $("verdictSub").textContent = tr("scoreSub")(r.score_real);
    $("verdictScore").textContent = `${pct}%`;

    $("meterMarker").style.left = `${Math.max(2, Math.min(98, r.score_real * 100))}%`;
    const flipped = (r.formula > 0.5) !== isReal;
    $("meterNote").textContent = flipped
      ? tr("noteFlipped")(r.formula, r.score_real)
      : tr("noteSafe")(r.formula, r.correction);

    $("timingPill").textContent = lang === "zh"
      ? `耗时 ${(r._ms.decode + r._ms.score).toFixed(0)} ms`
      : `${(r._ms.decode + r._ms.score).toFixed(0)} ms`;

    // 3 Human-Readable Reason Bars
    const alignVal = Math.max(0, Math.min(1, r._meta.relation));
    const titleVal = Math.max(0, Math.min(1, r._meta.titleScore));
    const dynVal = Math.max(0, Math.min(1, 1 - r.terms.principal));

    const classifyLevel = (v, good, warn, bad) => v >= 0.62 ? ["good", good] : (v >= 0.35 ? ["warn", warn] : ["bad", bad]);
    const items = [
      { name: tr("r1Name"), desc: tr("r1Desc"), val: alignVal, ...(() => { const [c, l] = classifyLevel(alignVal, tr("lvlGood"), tr("lvlWarn"), tr("lvlBad")); return { cls: c, lbl: l }; })() },
      { name: tr("r2Name"), desc: tr("r2Desc"), val: titleVal, ...(() => { const [c, l] = classifyLevel(titleVal, tr("lvlGood"), tr("lvlWarn"), tr("lvlBad")); return { cls: c, lbl: l }; })() },
      { name: tr("r3Name"), desc: tr("r3Desc"), val: dynVal, ...(() => { const [c, l] = classifyLevel(dynVal, tr("lvlDyn"), tr("lvlMid"), tr("lvlStatic")); return { cls: c, lbl: l }; })() },
    ];

    const list = $("reasonList");
    list.replaceChildren();
    for (const it of items) {
      const div = document.createElement("div");
      div.className = "reason-item";
      div.innerHTML = `
        <div class="reason-top">
          <strong>${it.name}</strong>
          <span class="reason-badge ${it.cls}">${it.lbl} · ${Math.round(it.val * 100)}%</span>
        </div>
        <div class="reason-bar ${it.cls}"><i style="width:${Math.max(4, Math.round(it.val * 100))}%"></i></div>
        <div class="reason-desc">${it.desc}</div>
      `;
      list.appendChild(div);
    }

    // Collapsible JSON
    const publicJson = {
      label: r.label,
      score_real: Number(r.score_real.toFixed(6)),
      formula: Number(r.formula.toFixed(6)),
      correction: Number(r.correction.toFixed(6)),
      confidence: Number(r.confidence.toFixed(6)),
      terms: Object.fromEntries(Object.entries(r.terms).map(([k, v]) => [k, Number(v.toFixed(6))])),
      partial_decode: r.partial_decode,
    };
    const jsonStr = JSON.stringify(publicJson, null, 2);
    $("jsonOut").textContent = jsonStr;
    $("jsonOut").dataset.raw = jsonStr;

    // Collapsible Advanced Details
    $("principalCode").textContent = `principal = ${r.terms.principal.toFixed(4)}`;
    $("formulaCode").textContent = `s_raw = ${r.formula.toFixed(4)}`;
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
    const rawBox = $("rawTerms");
    rawBox.replaceChildren();
    for (const [k, v] of Object.entries(r.terms)) {
      const chip = document.createElement("div");
      chip.className = "raw-chip";
      chip.innerHTML = `<code>${k}</code><strong>${v.toFixed(4)}</strong>`;
      rawBox.appendChild(chip);
    }
  }

  function handleFile(file) {
    if (!file) return;
    activeExample = null;
    renderExamples();
    if (uploadedBlobUrl) URL.revokeObjectURL(uploadedBlobUrl);
    uploadedBlobUrl = URL.createObjectURL(file);
    showVideoUrl(uploadedBlobUrl);
    cachedFrames = null;
    cachedSpectrum = null;
    $("timingPill").textContent = lang === "zh" ? "已上传，点击开始检测" : "Ready";
  }

  // Events
  $("locale").addEventListener("click", () => { lang = lang === "zh" ? "en" : "zh"; applyLocale(); });
  $("uploadBtn").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));
  $("clearBtn").addEventListener("click", () => {
    activeExample = null; currentVideoUrl = null;
    if (uploadedBlobUrl) { URL.revokeObjectURL(uploadedBlobUrl); uploadedBlobUrl = null; }
    $("videoEl").removeAttribute("src"); $("videoEl").load(); $("videoEl").hidden = true;
    applyVideoAspect(0, 0);
    $("videoPlaceholder").hidden = false;
    $("titleInput").value = ""; $("ocrInput").value = "";
    cachedFrames = null; cachedSpectrum = null; latestResult = null;
    $("resultWaiting").hidden = false; $("resultBody").hidden = true;
    $("timingPill").textContent = lang === "zh" ? "就绪" : "Ready";
    $("jsonOut").textContent = "{ }"; $("copyBtn").disabled = $("downloadBtn").disabled = true;
    renderExamples();
  });

  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("drag"); if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });

  $("titleInput").addEventListener("input", () => { if (latestResult) runScoringOnly(); });
  $("ocrInput").addEventListener("input", () => { if (latestResult) runScoringOnly(); });
  $("limitSlider").addEventListener("input", () => {
    $("limitValue").textContent = Number($("limitSlider").value).toFixed(2);
    if (latestResult) runScoringOnly();
  });
  $("runBtn").addEventListener("click", () => runFullDetection());
  $("copyBtn").addEventListener("click", async () => { try { await navigator.clipboard.writeText($("jsonOut").dataset.raw || ""); } catch (_) {} });
  $("downloadBtn").addEventListener("click", () => {
    const raw = $("jsonOut").dataset.raw || "";
    if (!raw) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([raw], { type: "application/json" }));
    a.download = "fakesv_result.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  const params = new URLSearchParams(window.location.search);
  if (params.get("lang") === "en") lang = "en";
  applyLocale();
  selectExample(EXAMPLES[0]);
})();
