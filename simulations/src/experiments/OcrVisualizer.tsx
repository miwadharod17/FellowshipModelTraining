
import { useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent } from "react";

import {
  OCR_SAMPLES,
  computeEditBreakdown,
  renderSampleToCanvas,
  runOcrPipeline,
  type CharBox,
  type OcrParams,
  type SegmentationMode,
} from "../core/ocr";

import "./ocr.css";

type StageView = "all" | "grayscale" | "binarized" | "segmented";

type LoggedRun = {
  id: number;
  source: string;
  noise: string;
  blur: string;
  skew: string;
  threshold: number;
  text: string;
  cer: string;
};

type OcrWord = {
  text: string;
  confidence: number;
  x: number;
  y: number;
  width: number;
  height: number;
  block_num: number;
  par_num: number;
  line_num: number;
};

type OcrResponse = {
  recognized_text: string;
  words: OcrWord[];
  word_count: number;
  mean_confidence: number;
  image_width: number;
  image_height: number;
  engine: string;
};

const DEFAULT_PARAMS: OcrParams = {
  threshold: 128,
  noise: 0,
  blur: 0,
  skew: 0,
  segmentationMode: "projection",
};

async function recognizeWithBackend(
  dataUrl: string
): Promise<OcrResponse> {
  const blob = await (await fetch(dataUrl)).blob();

  const formData = new FormData();
  formData.append("file", blob, "preprocessed.png");

  const response = await fetch("http://127.0.0.1:8001/api/ocr", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `OCR request failed (${response.status})`);
  }

  return response.json() as Promise<OcrResponse>;
}

export default function OcrVisualizer() {
  const [sampleId, setSampleId] = useState<string>(OCR_SAMPLES[0].id);

  const [uploadedCanvas, setUploadedCanvas] =
    useState<HTMLCanvasElement | null>(null);

  const [uploadedName, setUploadedName] = useState("");

  const [customRefText, setCustomRefText] = useState("");

  const [params, setParams] = useState<OcrParams>(DEFAULT_PARAMS);

  const [stageView, setStageView] = useState<StageView>("all");

  const [selectedBoxIdx, setSelectedBoxIdx] = useState<number | null>(null);

  const [runs, setRuns] = useState<LoggedRun[]>([]);

  const [recognition, setRecognition] = useState<OcrResponse | null>(null);

  const [recognitionLoading, setRecognitionLoading] = useState(false);

  const [recognitionError, setRecognitionError] = useState("");

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // --------------------------------------------------
  // Active sample and source image
  // --------------------------------------------------

  const activeSample = useMemo(
    () => OCR_SAMPLES.find(s => s.id === sampleId) ?? OCR_SAMPLES[0],
    [sampleId]
  );

  const sourceCanvas = useMemo(() => {
    if (uploadedCanvas) return uploadedCanvas;

    return renderSampleToCanvas(activeSample);
  }, [uploadedCanvas, activeSample]);

  const referenceText = uploadedCanvas
    ? customRefText.trim()
      ? customRefText
      : undefined
    : activeSample.referenceText;

  // --------------------------------------------------
  // Browser-side preprocessing and segmentation
  // --------------------------------------------------

  const result = useMemo(
    () => runOcrPipeline(sourceCanvas, params, referenceText),
    [sourceCanvas, params, referenceText]
  );

  // --------------------------------------------------
  // Actual Tesseract backend recognition
  // --------------------------------------------------

  useEffect(() => {
    let cancelled = false;

    setRecognition(null);
    setRecognitionError("");
    setRecognitionLoading(true);

    const run = async () => {
      try {
        const response = await recognizeWithBackend(
          result.binarizedDataUrl
        );

        if (!cancelled) {
          setRecognition(response);
        }
      } catch (error) {
        if (!cancelled) {
          setRecognitionError(
            error instanceof Error
              ? error.message
              : "OCR recognition failed."
          );
        }
      } finally {
        if (!cancelled) {
          setRecognitionLoading(false);
        }
      }
    };

    void run();

    return () => {
      cancelled = true;
    };
  }, [result.binarizedDataUrl]);

  // --------------------------------------------------
  // CER and WER
  // --------------------------------------------------

  const edits = useMemo(() => {
    if (referenceText === undefined || !recognition) {
      return null;
    }

    return computeEditBreakdown(
      referenceText,
      recognition.recognized_text
    );
  }, [referenceText, recognition]);

  // --------------------------------------------------
  // Selected segmented region
  // --------------------------------------------------

  useEffect(() => {
    if (
      selectedBoxIdx !== null &&
      selectedBoxIdx >= result.boxes.length
    ) {
      setSelectedBoxIdx(null);
    }
  }, [result.boxes.length, selectedBoxIdx]);

  const activeBox: CharBox | null =
    selectedBoxIdx !== null
      ? result.boxes[selectedBoxIdx] ?? null
      : result.boxes[0] ?? null;

  // --------------------------------------------------
  // Parameter controls
  // --------------------------------------------------

  const updateParam = <K extends keyof OcrParams>(
    key: K,
    value: OcrParams[K]
  ) => {
    setParams(prev => ({
      ...prev,
      [key]: value,
    }));
  };

  const resetDegradations = () => {
    setParams(DEFAULT_PARAMS);
  };

  // --------------------------------------------------
  // Image upload
  // --------------------------------------------------

  const handleUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];

    if (!file) return;

    const reader = new FileReader();

    reader.onload = () => {
      const img = new Image();

      img.onload = () => {
        const maxW = 580;
        const maxH = 260;

        const scale = Math.min(
          1,
          maxW / img.width,
          maxH / img.height
        );

        const w = Math.max(80, Math.round(img.width * scale));
        const h = Math.max(60, Math.round(img.height * scale));

        const canvas = document.createElement("canvas");

        canvas.width = w;
        canvas.height = h;

        const ctx = canvas.getContext("2d");

        if (!ctx) {
          setRecognitionError("Unable to process the uploaded image.");
          return;
        }

        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);

        ctx.drawImage(img, 0, 0, w, h);

        setUploadedCanvas(canvas);
        setUploadedName(file.name);
        setCustomRefText("");
        setSelectedBoxIdx(null);
      };

      if (typeof reader.result === "string") {
        img.src = reader.result;
      }
    };

    reader.readAsDataURL(file);

    e.target.value = "";
  };

  const selectSample = (id: string) => {
    setUploadedCanvas(null);
    setUploadedName("");
    setCustomRefText("");
    setSampleId(id);
    setSelectedBoxIdx(null);
  };

  // --------------------------------------------------
  // Observation log
  // --------------------------------------------------

  const logCurrentRun = () => {
    if (!recognition || recognitionLoading) return;

    setRuns(prev => [
      {
        id: Date.now(),
        source: uploadedCanvas
          ? uploadedName || "Uploaded"
          : activeSample.label,
        noise: `${Math.round(params.noise * 100)}%`,
        blur: `${params.blur.toFixed(1)} px`,
        skew: `${params.skew.toFixed(1)}°`,
        threshold: params.threshold,
        text: recognition.recognized_text || "—",
        cer: edits
          ? `${(edits.cer * 100).toFixed(1)}%`
          : "—",
      },
      ...prev.slice(0, 9),
    ]);
  };

  const maxColInk = Math.max(1, ...result.colProfile);

  // --------------------------------------------------
  // UI
  // --------------------------------------------------

  return (
    <main className="lab-shell">

      {/* Header */}

      <header className="hero">
        <div>
          <p className="eyebrow">
            STAGE 5 · ARTIFICIAL INTELLIGENCE
          </p>

          <h1>Optical Character Recognition (OCR)</h1>

          <p className="subtitle">
            Follow an image of text through grayscale conversion,
            binarization, segmentation and pretrained Tesseract
            recognition.
          </p>
        </div>

        <span className="experiment-tag">
          AI-6 · ADVANCED
        </span>
      </header>

      {/* Controls */}

      <section className="control-panel ocr-controls">

        <div className="control-group">
          <label>Sample text image</label>

          <select
            value={uploadedCanvas ? "__uploaded__" : sampleId}
            onChange={e => {
              if (e.target.value !== "__uploaded__") {
                selectSample(e.target.value);
              }
            }}
          >
            {OCR_SAMPLES.map(sample => (
              <option key={sample.id} value={sample.id}>
                {sample.label}
              </option>
            ))}

            {uploadedCanvas && (
              <option value="__uploaded__">
                Uploaded: {uploadedName}
              </option>
            )}
          </select>
        </div>

        <div className="control-group">
          <label>
            Threshold T <strong>{params.threshold}</strong>
          </label>

          <input
            type="range"
            min="10"
            max="245"
            step="1"
            value={params.threshold}
            onChange={e =>
              updateParam("threshold", Number(e.target.value))
            }
          />
        </div>

        <div className="control-group">
          <label>
            Noise <strong>{Math.round(params.noise * 100)}%</strong>
          </label>

          <input
            type="range"
            min="0"
            max="0.35"
            step="0.01"
            value={params.noise}
            onChange={e =>
              updateParam("noise", Number(e.target.value))
            }
          />
        </div>

        <div className="control-group">
          <label>
            Blur radius <strong>{params.blur.toFixed(1)} px</strong>
          </label>

          <input
            type="range"
            min="0"
            max="4"
            step="0.2"
            value={params.blur}
            onChange={e =>
              updateParam("blur", Number(e.target.value))
            }
          />
        </div>

        <div className="control-group">
          <label>
            Skew angle <strong>{params.skew.toFixed(1)}°</strong>
          </label>

          <input
            type="range"
            min="-8"
            max="8"
            step="0.5"
            value={params.skew}
            onChange={e =>
              updateParam("skew", Number(e.target.value))
            }
          />
        </div>

        <div className="control-group">
          <label>Segmentation</label>

          <div className="segmented">
            {(["projection", "components"] as SegmentationMode[]).map(mode => (
              <button
                key={mode}
                className={
                  params.segmentationMode === mode ? "selected" : ""
                }
                onClick={() =>
                  updateParam("segmentationMode", mode)
                }
              >
                {mode === "projection"
                  ? "Projection"
                  : "Components"}
              </button>
            ))}
          </div>
        </div>

      </section>

      {/* Main workspace */}

      <div className="workspace">

        <section className="board-panel">

          {/* Pipeline heading */}

          <div className="panel-heading">
            <div>
              <h2>OCR pipeline stages</h2>

              <p>
                {uploadedCanvas
                  ? `Custom image (${result.width} × ${result.height} px)`
                  : activeSample.description}
              </p>
            </div>

            <div className="inline-actions">

              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="sr-only"
                onChange={handleUpload}
              />

              <button
                className="button secondary"
                onClick={() => fileInputRef.current?.click()}
              >
                Upload image
              </button>

              <button
                className="button secondary"
                onClick={resetDegradations}
              >
                Reset sliders
              </button>

            </div>
          </div>

          {/* Stage navigation */}

          <div className="stage-tabs">
            {(
              [
                ["all", "All stages"],
                ["grayscale", "1. Grayscale"],
                ["binarized", "2. Binarized"],
                ["segmented", "3. Segmented boxes"],
              ] as [StageView, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                className={stageView === key ? "selected" : ""}
                onClick={() => setStageView(key)}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Pipeline visualizations */}

          <div className="ocr-stages">

            {/* Grayscale */}

            {(stageView === "all" || stageView === "grayscale") && (
              <div className="ocr-stage-card">

                <div className="ocr-stage-head">
                  <span>1. Grayscale + degradations</span>

                  <small>
                    g = 0.299R + 0.587G + 0.114B
                  </small>
                </div>

                <div className="ocr-img-frame">
                  <img
                    src={result.grayscaleDataUrl}
                    alt="Grayscale degraded text"
                  />
                </div>

              </div>
            )}

            {/* Binarization */}

            {(stageView === "all" || stageView === "binarized") && (
              <div className="ocr-stage-card">

                <div className="ocr-stage-head">
                  <span>
                    2. Binarized (T = {params.threshold})
                  </span>

                  <small>
                    Ink if g ≤ {params.threshold} ·
                    Otsu reference T = {result.otsuThreshold}
                  </small>
                </div>

                <div className="ocr-img-frame">
                  <img
                    src={result.binarizedDataUrl}
                    alt="Binarized text"
                  />
                </div>

              </div>
            )}

            {/* Segmentation */}

            {(stageView === "all" || stageView === "segmented") && (
              <div className="ocr-stage-card">

                <div className="ocr-stage-head">
                  <span>
                    3. Segmented character regions ({result.boxes.length} found ·{" "}
                    {params.segmentationMode === "projection"
                      ? "Projection profile"
                      : "Connected components"}
                    )
                  </span>

                  <small>
                    Click a region to inspect its geometry
                  </small>
                </div>

                <div className="ocr-img-frame ocr-overlay-wrap">

                  <svg
                    viewBox={`0 0 ${result.width} ${result.height}`}
                    className="ocr-svg-stage"
                    role="img"
                    aria-label="Segmented character bounding boxes"
                  >

                    <image
                      href={result.binarizedDataUrl}
                      x={0}
                      y={0}
                      width={result.width}
                      height={result.height}
                    />

                    {result.boxes.map((box, idx) => {
                      const isSelected = selectedBoxIdx === idx;

                      return (
                        <g
                          key={`${box.x}-${box.y}-${idx}`}
                          className="ocr-box-group"
                          onClick={() => setSelectedBoxIdx(idx)}
                        >
                          <rect
                            x={box.x}
                            y={box.y}
                            width={box.width}
                            height={box.height}
                            fill={
                              isSelected
                                ? "rgba(75, 209, 192, 0.22)"
                                : "rgba(75, 209, 192, 0.06)"
                            }
                            stroke={
                              isSelected ? "#ffffff" : "#4bd1c0"
                            }
                            strokeWidth={isSelected ? 2.2 : 1.4}
                          />
                        </g>
                      );
                    })}

                  </svg>

                </div>

                {/* Projection profile */}

                <div className="projection-strip">

                  <div className="ocr-stage-head">
                    <span>
                      Column projection profile (ink pixels per column)
                    </span>

                    <small>
                      Zero-ink gaps separate regions
                    </small>
                  </div>

                  <svg
                    viewBox={`0 0 ${result.width} 48`}
                    preserveAspectRatio="none"
                    className="projection-svg"
                  >
                    {result.colProfile.map((val, x) => {
                      if (val === 0) return null;

                      const barH = (val / maxColInk) * 44;

                      return (
                        <rect
                          key={x}
                          x={x}
                          y={48 - barH}
                          width={1}
                          height={barH}
                          fill="#4bc4ae"
                          opacity={0.85}
                        />
                      );
                    })}
                  </svg>

                </div>

              </div>
            )}

          </div>

          {/* Actual OCR output */}

          <div className="ocr-output-box">

            <div className="ocr-output-head">

              <div>
                <span className="eyebrow-inline">
                  RECOGNISED TEXT · TESSERACT OCR 5
                </span>

                <p className="recognized-line">
                  {recognitionLoading
                    ? "Recognising text..."
                    : recognitionError
                      ? "Recognition failed"
                      : recognition?.recognized_text || "No text recognised"}
                </p>
              </div>

              <button
                className="button primary"
                onClick={logCurrentRun}
                disabled={!recognition || recognitionLoading}
              >
                Record run
              </button>

            </div>

            {/* Backend errors */}

            {recognitionError && (
              <p className="ocr-error">
                Backend error: {recognitionError}
              </p>
            )}

            {/* Word-level confidence */}

            {recognition && (
              <div className="ocr-word-confidence">

                <strong>Word-level confidence</strong>

                <div className="char-chips">

                  {recognition.words.map((word, idx) => (
                    <div
                      key={`${word.x}-${word.y}-${idx}`}
                      className="char-chip"
                      title={`Tesseract confidence: ${(word.confidence * 100).toFixed(1)}%`}
                    >
                      <strong>{word.text}</strong>

                      <span>
                        {(word.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}

                </div>

              </div>
            )}

            {/* Reference text for uploaded images */}

            {uploadedCanvas && (
              <div className="ref-input-row">

                <label htmlFor="ocr-custom-ref">
                  Optional reference text (to compute CER and WER):
                </label>

                <input
                  id="ocr-custom-ref"
                  type="text"
                  placeholder="Type expected text..."
                  value={customRefText}
                  onChange={e => setCustomRefText(e.target.value)}
                />

              </div>
            )}

          </div>

        </section>

        {/* Right-side metrics and details */}

        <aside className="side-column">

          {/* Evaluation metrics */}

          <section className="stats-panel">

            <h2>Evaluation metrics</h2>

            <div className="metric-grid">

              <div className="metric">
                <span>CER (error rate)</span>

                <strong>
                  {edits
                    ? `${(edits.cer * 100).toFixed(1)}%`
                    : "—"}
                </strong>
              </div>

              <div className="metric">
                <span>WER (word error)</span>

                <strong>
                  {edits
                    ? `${(edits.wer * 100).toFixed(1)}%`
                    : "—"}
                </strong>
              </div>

              <div className="metric">
                <span>Mean word confidence</span>

                <strong>
                  {recognition
                    ? `${(recognition.mean_confidence * 100).toFixed(1)}%`
                    : "—"}
                </strong>
              </div>

              <div className="metric">
                <span>Segmented regions</span>

                <strong>{result.boxes.length}</strong>
              </div>

              <div className="metric">
                <span>Recognised words</span>

                <strong>
                  {recognition?.word_count ?? "—"}
                </strong>
              </div>

            </div>

            {/* Recognition status */}

            <div
              className={`status ${
                edits
                  ? edits.cer === 0
                    ? "success"
                    : edits.cer <= 0.25
                      ? ""
                      : "warning"
                  : ""
              }`}
            >
              {recognitionLoading
                ? "Running pretrained OCR engine..."
                : recognitionError
                  ? "OCR backend unavailable. Check that the AI-6 backend is running."
                  : edits
                    ? edits.cer === 0
                      ? `Exact match against reference "${referenceText}"`
                      : `S=${edits.substitutions}, D=${edits.deletions}, I=${edits.insertions} over N=${edits.referenceLength} chars`
                    : uploadedCanvas
                      ? "Enter reference text to measure CER and WER."
                      : "OCR recognition completed. Reference comparison unavailable."}
            </div>

            {/* CER formula */}

            {edits && (
              <div className="formula">
                CER = ({edits.substitutions} + {edits.deletions} + {edits.insertions}) /{" "}
                {edits.referenceLength} = {edits.cer.toFixed(3)}
              </div>
            )}

          </section>

          {/* Selected region details */}

          <section className="details-panel">

            <h2>Selected segmented region & geometry</h2>

            {activeBox ? (
              <>

                <div className="detail-row">
                  <span>Region index</span>

                  <strong>
                    {selectedBoxIdx !== null
                      ? selectedBoxIdx + 1
                      : 1}
                  </strong>
                </div>

                <div className="detail-row">
                  <span>Bounding box origin</span>

                  <strong>
                    ({activeBox.x}, {activeBox.y})
                  </strong>
                </div>

                <div className="detail-row">
                  <span>Region dimensions</span>

                  <strong>
                    {activeBox.width} × {activeBox.height} px
                  </strong>
                </div>

                <div className="detail-row">
                  <span>Otsu threshold reference</span>

                  <strong>
                    T = {result.otsuThreshold}
                  </strong>
                </div>

                <div className="detail-row">
                  <span>Skew drift (w · tan θ)</span>

                  <strong>
                    {result.skewDriftPx.toFixed(1)} px
                  </strong>
                </div>

              </>
            ) : (
              <p className="muted">
                No regions segmented. Try adjusting threshold T.
              </p>
            )}

          </section>

        </aside>

      </div>

      {/* Observation log */}

      {runs.length > 0 && (
        <section className="comparison-panel">

          <h2>Observation log</h2>

          <p>
            Recorded runs comparing image degradations, threshold T,
            recognised text and CER.
          </p>

          <div className="table-scroll">

            <table>
              <thead>
                <tr>
                  <th>Source</th>
                  <th>Noise</th>
                  <th>Blur</th>
                  <th>Skew</th>
                  <th>Threshold</th>
                  <th>Recognised text</th>
                  <th>CER</th>
                </tr>
              </thead>

              <tbody>
                {runs.map(run => (
                  <tr key={run.id}>
                    <td>{run.source}</td>
                    <td>{run.noise}</td>
                    <td>{run.blur}</td>
                    <td>{run.skew}</td>
                    <td>{run.threshold}</td>

                    <td>
                      <code>{run.text}</code>
                    </td>

                    <td>{run.cer}</td>
                  </tr>
                ))}
              </tbody>
            </table>

          </div>

        </section>
      )}

      {/* Learning section */}

      <section className="learning-panel">

        <h2>What to observe</h2>

        <div className="learning-grid">

          <article>
            <h3>Binarization &amp; threshold T</h3>

            <p>
              Too low a threshold breaks thin strokes into fragments;
              too high turns background noise into ink. Otsu's method
              estimates an automatic threshold by maximising
              between-class variance.
            </p>
          </article>

          <article>
            <h3>Projection profile &amp; skew</h3>

            <p>
              Column projection sums ink vertically. Blur and skew
              can fill zero-ink gaps between adjacent characters,
              making segmentation more difficult.
            </p>
          </article>

          <article>
            <h3>Pretrained recognition &amp; CER</h3>

            <p>
              Tesseract provides recognized words and word-level
              confidence. Character errors are measured using
              Levenshtein edit distance:
              {" "}
              <code>CER = (S + D + I) / N</code>.
            </p>
          </article>

        </div>

        <p className="footnote">
          Recognition uses the pretrained Tesseract OCR 5 engine;
          no model training occurs in this experiment. Tesseract
          confidence is word-level, not character-level. Adaptive
          thresholding, Transformer OCR (TrOCR) and language-model
          post-processing are covered in the theory notes.
        </p>

      </section>

    </main>
  );
}
