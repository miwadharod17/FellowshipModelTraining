export type SegmentationMode = "projection" | "components";

export type OcrParams = {
  threshold: number;
  noise: number;
  blur: number;
  skew: number;
  segmentationMode: SegmentationMode;
};

export type SampleImageSpec = {
  id: string;
  label: string;
  description: string;
  referenceText: string;
  font: string;
  width: number;
  height: number;
  bgColor?: string;
  inkColor?: string;
};

export type CharBox = {
  x: number;
  y: number;
  width: number;
  height: number;
  lineIndex: number;
  spaceBefore: boolean;
  char: string;
  confidence: number;
  secondBest?: { char: string; confidence: number };
};

export type EditBreakdown = {
  substitutions: number;
  deletions: number;
  insertions: number;
  referenceLength: number;
  distance: number;
  cer: number;
  wordDistance: number;
  wordCount: number;
  wer: number;
};

export type OcrPipelineResult = {
  width: number;
  height: number;
  grayscaleDataUrl: string;
  binarizedDataUrl: string;
  otsuThreshold: number;
  skewDriftPx: number;
  rowProfile: number[];
  colProfile: number[];
  boxes: CharBox[];
  recognizedText: string;
  meanConfidence: number;
  edits: EditBreakdown | null;
};

export const OCR_SAMPLES: SampleImageSpec[] = [
  {
    id: "hello-world",
    label: "HELLO WORLD",
    description: "Handbook worked example (11 chars including space)",
    referenceText: "HELLO WORLD",
    font: "700 42px Arial, Helvetica, sans-serif",
    width: 520,
    height: 130,
  },
  {
    id: "cat-sat",
    label: "the cat sat",
    description: "Lowercase WER vs CER worked example (3 words, 11 chars)",
    referenceText: "the cat sat",
    font: "600 42px Arial, Helvetica, sans-serif",
    width: 520,
    height: 130,
  },
  {
    id: "ocr-lab",
    label: "OCR LAB 2026",
    description: "Mixed letters and digits under degradation",
    referenceText: "OCR LAB 2026",
    font: "700 40px Arial, Helvetica, sans-serif",
    width: 520,
    height: 130,
  },
  {
    id: "confusables",
    label: "0O 1lI 5S 8B",
    description: "Classic OCR confusable glyphs (zero/O, one/l/I, 5/S, 8/B)",
    referenceText: "0O 1lI 5S 8B",
    font: "700 38px Arial, Helvetica, sans-serif",
    width: 520,
    height: 130,
  },
  {
    id: "plate",
    label: "MH 02 AB 4092",
    description: "License-plate style alphanumeric recognition",
    referenceText: "MH 02 AB 4092",
    font: "700 38px 'Courier New', monospace",
    width: 520,
    height: 130,
    bgColor: "#f1f4f8",
    inkColor: "#141a24",
  },
];

function makeRandom(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function renderSampleToCanvas(sample: SampleImageSpec): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = sample.width;
  canvas.height = sample.height;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = sample.bgColor ?? "#f8fafc";
  ctx.fillRect(0, 0, sample.width, sample.height);

  // Subtle paper grain so Otsu & threshold histogram looks realistic
  const rand = makeRandom(sample.id.length * 997 + 17);
  const img = ctx.getImageData(0, 0, sample.width, sample.height);
  for (let i = 0; i < img.data.length; i += 4) {
    const jitter = Math.round((rand() - 0.5) * 8);
    img.data[i] = Math.min(255, Math.max(0, img.data[i] + jitter));
    img.data[i + 1] = Math.min(255, Math.max(0, img.data[i + 1] + jitter));
    img.data[i + 2] = Math.min(255, Math.max(0, img.data[i + 2] + jitter));
  }
  ctx.putImageData(img, 0, 0);

  ctx.fillStyle = sample.inkColor ?? "#111827";
  ctx.font = sample.font;
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";
  ctx.fillText(sample.referenceText, sample.width / 2, sample.height / 2);
  return canvas;
}

function toGrayscale(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  const gray = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const idx = i * 4;
    gray[i] = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
  }
  return gray;
}

function applySkew(src: Float32Array, width: number, height: number, angleDeg: number): Float32Array {
  if (Math.abs(angleDeg) < 0.05) return src;
  const out = new Float32Array(width * height);
  const rad = (-angleDeg * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const cx = width / 2;
  const cy = height / 2;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dx = x - cx;
      const dy = y - cy;
      const sx = dx * cos - dy * sin + cx;
      const sy = dx * sin + dy * cos + cy;
      if (sx < 0 || sx >= width - 1 || sy < 0 || sy >= height - 1) {
        out[y * width + x] = 248;
        continue;
      }
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      const v00 = src[y0 * width + x0];
      const v10 = src[y0 * width + x0 + 1];
      const v01 = src[(y0 + 1) * width + x0];
      const v11 = src[(y0 + 1) * width + x0 + 1];
      out[y * width + x] =
        v00 * (1 - fx) * (1 - fy) +
        v10 * fx * (1 - fy) +
        v01 * (1 - fx) * fy +
        v11 * fx * fy;
    }
  }
  return out;
}

function boxBlurPass(src: Float32Array, width: number, height: number, radius: number): Float32Array {
  const temp = new Float32Array(width * height);
  const out = new Float32Array(width * height);
  const r = Math.max(1, Math.round(radius));

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let sum = 0;
      let count = 0;
      const xStart = Math.max(0, x - r);
      const xEnd = Math.min(width - 1, x + r);
      for (let kx = xStart; kx <= xEnd; kx++) {
        sum += src[rowOff + kx];
        count++;
      }
      temp[rowOff + x] = sum / count;
    }
  }

  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      let sum = 0;
      let count = 0;
      const yStart = Math.max(0, y - r);
      const yEnd = Math.min(height - 1, y + r);
      for (let ky = yStart; ky <= yEnd; ky++) {
        sum += temp[ky * width + x];
        count++;
      }
      out[y * width + x] = sum / count;
    }
  }
  return out;
}

function applyBlur(src: Float32Array, width: number, height: number, radius: number): Float32Array {
  if (radius <= 0.05) return src;
  const rLow = Math.floor(radius);
  const rHigh = Math.ceil(radius);
  const frac = radius - rLow;
  const lowImg = rLow === 0 ? src : boxBlurPass(src, width, height, rLow);
  if (frac < 0.01 || rLow === rHigh) return lowImg;
  const highImg = boxBlurPass(src, width, height, rHigh);
  const out = new Float32Array(width * height);
  for (let i = 0; i < out.length; i++) {
    out[i] = lowImg[i] * (1 - frac) + highImg[i] * frac;
  }
  return out;
}

function applyNoise(src: Float32Array, noiseLevel: number): Float32Array {
  if (noiseLevel <= 0.001) return src;
  const out = new Float32Array(src.length);
  const rand = makeRandom(1337);
  const saltPepperProb = noiseLevel * 0.22;
  const gaussianAmp = noiseLevel * 120;

  for (let i = 0; i < src.length; i++) {
    const r = rand();
    if (r < saltPepperProb * 0.5) {
      out[i] = 15 + rand() * 35; // pepper speck
    } else if (r < saltPepperProb) {
      out[i] = 225 + rand() * 30; // salt speck
    } else {
      const u1 = Math.max(1e-6, rand());
      const u2 = rand();
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      out[i] = Math.min(255, Math.max(0, src[i] + z * gaussianAmp));
    }
  }
  return out;
}

export function computeOtsuThreshold(gray: Float32Array): number {
  const hist = new Uint32Array(256);
  for (let i = 0; i < gray.length; i++) {
    hist[Math.min(255, Math.max(0, Math.round(gray[i])))]++;
  }
  const total = gray.length;
  let sumAll = 0;
  for (let t = 0; t < 256; t++) sumAll += t * hist[t];

  let sumBg = 0;
  let weightBg = 0;
  let maxVar = -1;
  let bestT = 128;

  for (let t = 0; t < 256; t++) {
    weightBg += hist[t];
    if (weightBg === 0) continue;
    const weightFg = total - weightBg;
    if (weightFg === 0) break;
    sumBg += t * hist[t];
    const meanBg = sumBg / weightBg;
    const meanFg = (sumAll - sumBg) / weightFg;
    const betweenVar = weightBg * weightFg * (meanBg - meanFg) * (meanBg - meanFg);
    if (betweenVar > maxVar) {
      maxVar = betweenVar;
      bestT = t;
    }
  }
  return bestT;
}

function grayToDataUrl(gray: Float32Array, width: number, height: number): string {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(width, height);
  for (let i = 0; i < width * height; i++) {
    const v = Math.min(255, Math.max(0, Math.round(gray[i])));
    const idx = i * 4;
    img.data[idx] = v;
    img.data[idx + 1] = v;
    img.data[idx + 2] = v;
    img.data[idx + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL();
}

function binaryToDataUrl(binary: Uint8Array, width: number, height: number): string {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(width, height);
  for (let i = 0; i < width * height; i++) {
    const v = binary[i] ? 10 : 248;
    const idx = i * 4;
    img.data[idx] = v;
    img.data[idx + 1] = v;
    img.data[idx + 2] = v;
    img.data[idx + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL();
}

type RawBox = {
  x: number;
  y: number;
  width: number;
  height: number;
  lineIndex: number;
  spaceBefore: boolean;
};

function segmentProjection(binary: Uint8Array, width: number, height: number): {
  boxes: RawBox[];
  rowProfile: number[];
  colProfile: number[];
  lineHeights: number[];
} {
  const rowProfile = new Array<number>(height).fill(0);
  for (let y = 0; y < height; y++) {
    let sum = 0;
    const off = y * width;
    for (let x = 0; x < width; x++) sum += binary[off + x];
    rowProfile[y] = sum;
  }

  // Find horizontal text lines
  const lines: { y0: number; y1: number }[] = [];
  const minRowInk = Math.max(2, Math.floor(width * 0.005));
  let inLine = false;
  let lineStart = 0;
  for (let y = 0; y < height; y++) {
    if (rowProfile[y] >= minRowInk && !inLine) {
      inLine = true;
      lineStart = y;
    } else if (rowProfile[y] < minRowInk && inLine) {
      if (y - lineStart >= 6) lines.push({ y0: lineStart, y1: y - 1 });
      inLine = false;
    }
  }
  if (inLine && height - lineStart >= 6) lines.push({ y0: lineStart, y1: height - 1 });

  // Merge vertically adjacent lines separated by <= 3px (e.g., dots on i/j)
  const mergedLines: { y0: number; y1: number }[] = [];
  for (const ln of lines) {
    const prev = mergedLines[mergedLines.length - 1];
    if (prev && ln.y0 - prev.y1 <= 5) prev.y1 = ln.y1;
    else mergedLines.push({ ...ln });
  }

  const colProfile = new Array<number>(width).fill(0);
  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let y = 0; y < height; y++) sum += binary[y * width + x];
    colProfile[x] = sum;
  }

  const boxes: RawBox[] = [];
  const lineHeights: number[] = [];

  mergedLines.forEach((line, lineIndex) => {
    const lineH = line.y1 - line.y0 + 1;
    lineHeights.push(lineH);

    const lineCols = new Array<number>(width).fill(0);
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let y = line.y0; y <= line.y1; y++) sum += binary[y * width + x];
      lineCols[x] = sum;
    }

    const runs: { x0: number; x1: number }[] = [];
    let inRun = false;
    let runStart = 0;
    for (let x = 0; x < width; x++) {
      if (lineCols[x] > 0 && !inRun) {
        inRun = true;
        runStart = x;
      } else if (lineCols[x] === 0 && inRun) {
        runs.push({ x0: runStart, x1: x - 1 });
        inRun = false;
      }
    }
    if (inRun) runs.push({ x0: runStart, x1: width - 1 });

    // Filter out tiny isolated noise specks (< 3px wide & < 4 ink pixels)
    const validBoxes: { x0: number; x1: number; y0: number; y1: number }[] = [];
    for (const r of runs) {
      let minY = line.y1;
      let maxY = line.y0;
      let inkCount = 0;
      for (let y = line.y0; y <= line.y1; y++) {
        for (let x = r.x0; x <= r.x1; x++) {
          if (binary[y * width + x]) {
            inkCount++;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (inkCount >= 6 && maxY - minY + 1 >= 4) {
        validBoxes.push({ x0: r.x0, x1: r.x1, y0: minY, y1: maxY });
      }
    }

    const widths = validBoxes.map(b => b.x1 - b.x0 + 1).sort((a, b) => a - b);
    const medianW = widths.length ? widths[Math.floor(widths.length / 2)] : lineH * 0.6;
    const spaceThreshold = Math.max(8, Math.min(medianW * 0.62, lineH * 0.42));

    validBoxes.forEach((b, idx) => {
      const gap = idx > 0 ? b.x0 - validBoxes[idx - 1].x1 - 1 : 0;
      boxes.push({
        x: b.x0,
        y: b.y0,
        width: b.x1 - b.x0 + 1,
        height: b.y1 - b.y0 + 1,
        lineIndex,
        spaceBefore: idx > 0 && gap >= spaceThreshold,
      });
    });
  });

  return { boxes, rowProfile, colProfile, lineHeights };
}

function segmentComponents(binary: Uint8Array, width: number, height: number): {
  boxes: RawBox[];
  rowProfile: number[];
  colProfile: number[];
  lineHeights: number[];
} {
  const proj = segmentProjection(binary, width, height);
  const visited = new Uint8Array(width * height);
  const rawComponents: { x0: number; x1: number; y0: number; y1: number; area: number }[] = [];
  const queue = new Int32Array(width * height);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const startIdx = y * width + x;
      if (!binary[startIdx] || visited[startIdx]) continue;
      let head = 0;
      let tail = 0;
      queue[tail++] = startIdx;
      visited[startIdx] = 1;
      let minX = x, maxX = x, minY = y, maxY = y, area = 0;

      while (head < tail) {
        const idx = queue[head++];
        const cy = Math.floor(idx / width);
        const cx = idx - cy * width;
        area++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx;
            if (nx < 0 || nx >= width) continue;
            const nIdx = ny * width + nx;
            if (binary[nIdx] && !visited[nIdx]) {
              visited[nIdx] = 1;
              queue[tail++] = nIdx;
            }
          }
        }
      }

      if (area >= 6 && maxY - minY + 1 >= 4) {
        rawComponents.push({ x0: minX, x1: maxX, y0: minY, y1: maxY, area });
      }
    }
  }

  // Merge vertically aligned components (e.g., dot over 'i')
  rawComponents.sort((a, b) => a.x0 - b.x0);
  const merged: typeof rawComponents = [];
  for (const c of rawComponents) {
    const match = merged.find(
      m => Math.min(m.x1, c.x1) - Math.max(m.x0, c.x0) >= 0 && Math.abs(m.y0 - c.y0) < 36
    );
    if (match) {
      match.x0 = Math.min(match.x0, c.x0);
      match.x1 = Math.max(match.x1, c.x1);
      match.y0 = Math.min(match.y0, c.y0);
      match.y1 = Math.max(match.y1, c.y1);
      match.area += c.area;
    } else {
      merged.push({ ...c });
    }
  }

  merged.sort((a, b) => a.x0 - b.x0);
  const lineH = proj.lineHeights[0] ?? 32;
  const widths = merged.map(b => b.x1 - b.x0 + 1).sort((a, b) => a - b);
  const medianW = widths.length ? widths[Math.floor(widths.length / 2)] : lineH * 0.6;
  const spaceThreshold = Math.max(8, Math.min(medianW * 0.62, lineH * 0.42));

  const boxes: RawBox[] = merged.map((b, idx) => ({
    x: b.x0,
    y: b.y0,
    width: b.x1 - b.x0 + 1,
    height: b.y1 - b.y0 + 1,
    lineIndex: 0,
    spaceBefore: idx > 0 && b.x0 - merged[idx - 1].x1 - 1 >= spaceThreshold,
  }));

  return {
    boxes,
    rowProfile: proj.rowProfile,
    colProfile: proj.colProfile,
    lineHeights: proj.lineHeights.length ? proj.lineHeights : [lineH],
  };
}

function levenshteinTokens(a: string[], b: string[]): { S: number; D: number; I: number; dist: number } {
  const m = a.length;
  const n = b.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (a[i - 1] === b[j - 1]) dp[i][j] = dp[i - 1][j - 1];
      else dp[i][j] = 1 + Math.min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1]);
    }
  }

  // Backtrace S, D, I (a = reference, b = hypothesis)
  let i = m;
  let j = n;
  let S = 0, D = 0, I = 0;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && a[i - 1] === b[j - 1]) {
      i--;
      j--;
    } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
      S++;
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      D++;
      i--;
    } else {
      I++;
      j--;
    }
  }
  return { S, D, I, dist: dp[m][n] };
}

export function computeEditBreakdown(reference: string, hypothesis: string): EditBreakdown {
  const refChars = [...reference];
  const hypChars = [...hypothesis];
  const charEdits = levenshteinTokens(refChars, hypChars);
  const refWords = reference.trim() ? reference.trim().split(/\s+/) : [];
  const hypWords = hypothesis.trim() ? hypothesis.trim().split(/\s+/) : [];
  const wordEdits = levenshteinTokens(refWords, hypWords);

  return {
    substitutions: charEdits.S,
    deletions: charEdits.D,
    insertions: charEdits.I,
    referenceLength: refChars.length,
    distance: charEdits.dist,
    cer: refChars.length ? charEdits.dist / refChars.length : 0,
    wordDistance: wordEdits.dist,
    wordCount: refWords.length,
    wer: refWords.length ? wordEdits.dist / refWords.length : 0,
  };
}

export function runOcrPipeline(
  sourceCanvas: HTMLCanvasElement,
  params: OcrParams,
  referenceText?: string
): OcrPipelineResult {
  const width = sourceCanvas.width;
  const height = sourceCanvas.height;
  const ctx = sourceCanvas.getContext("2d")!;
  const rgba = ctx.getImageData(0, 0, width, height).data;

  const baseGray = toGrayscale(rgba, width, height);
  const skewed = applySkew(baseGray, width, height, params.skew);
  const blurred = applyBlur(skewed, width, height, params.blur);
  const degradedGray = applyNoise(blurred, params.noise);

  const otsuThreshold = computeOtsuThreshold(degradedGray);
  const binary = new Uint8Array(width * height);
  for (let i = 0; i < degradedGray.length; i++) {
    binary[i] = degradedGray[i] <= params.threshold ? 1 : 0;
  }

  const seg =
    params.segmentationMode === "projection"
      ? segmentProjection(binary, width, height)
      : segmentComponents(binary, width, height);

    // Segmentation only. Actual text recognition is performed by
  // the pretrained Tesseract OCR backend.
  const charBoxes: CharBox[] = seg.boxes.slice(0, 80).map(box => ({
    ...box,
    char: "",
    confidence: 0,
  }));

  const recognizedText = "";
  const meanConfidence = 0;

  const skewDriftPx = Math.abs(width * 0.7 * Math.tan((params.skew * Math.PI) / 180));

  return {
    width,
    height,
    grayscaleDataUrl: grayToDataUrl(degradedGray, width, height),
    binarizedDataUrl: binaryToDataUrl(binary, width, height),
    otsuThreshold,
    skewDriftPx,
    rowProfile: seg.rowProfile,
    colProfile: seg.colProfile,
    boxes: charBoxes,
    recognizedText,
    meanConfidence,
    edits: referenceText !== undefined ? computeEditBreakdown(referenceText, recognizedText) : null,
  };
}
