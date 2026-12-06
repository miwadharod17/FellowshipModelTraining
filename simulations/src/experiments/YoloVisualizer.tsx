
import { useEffect, useMemo, useRef, useState } from "react";
import {
  confidenceFilter,
  intersectionOverUnion,
  nonMaximumSuppression,
  SAMPLE_BOXES,
} from "../core/yolo";
import "./yolo.css";

const SAMPLE_IMAGE = "/yolo-sample.svg";
const API_URL = "http://127.0.0.1:8000";

const clamp = (v: number) => Math.max(0, Math.min(100, v));

type Detection = {
  class_id: number;
  class_name: string;
  confidence: number;
  box: {
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  };
};

type PredictionResult = {
  filename: string;
  detections: Detection[];
  detection_count: number;
  inference_ms: number;
  image_width: number;
  image_height: number;
  annotated_image: string;
  confidence_threshold: number;
  iou_threshold: number;
};

export default function YoloVisualizer() {
  const [confidence, setConfidence] = useState(0.25);
  const [iouThreshold, setIouThreshold] = useState(0.5);

  const [image, setImage] = useState(SAMPLE_IMAGE);
  const [uploaded, setUploaded] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);

  const [showGrid, setShowGrid] = useState(true);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const fileInputRef = useRef<HTMLInputElement>(null);
  const imageUrlRef = useRef<string | null>(null);

  const [a, setA] = useState({ x: 12, y: 15, w: 34, h: 32 });
  const [b, setB] = useState({ x: 28, y: 27, w: 34, h: 32 });
  const [drag, setDrag] = useState<"a" | "b" | null>(null);

  const confident = useMemo(
    () => confidenceFilter(SAMPLE_BOXES, confidence),
    [confidence]
  );

  const finalBoxes = useMemo(
    () => nonMaximumSuppression(confident, iouThreshold),
    [confident, iouThreshold]
  );

  const iou = intersectionOverUnion(a, b);

  const [observations, setObservations] = useState<
    {
      image: string;
      confidence: number;
      iou: number;
      raw: number;
      filtered: number;
      final: number;
    }[]
  >([]);

  useEffect(() => {
    return () => {
      if (imageUrlRef.current) {
        URL.revokeObjectURL(imageUrlRef.current);
      }
    };
  }, []);

  const onUpload = (file?: File) => {
    if (!file) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
      setError("Please upload a JPG, PNG, or WebP image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Image size must not exceed 10 MB.");
      return;
    }

    if (imageUrlRef.current) {
      URL.revokeObjectURL(imageUrlRef.current);
    }

    const url = URL.createObjectURL(file);
    imageUrlRef.current = url;

    setImage(url);
    setSelectedFile(file);
    setUploaded(true);
    setPrediction(null);
    setError("");
  };

  const runInference = async () => {
    if (!selectedFile) {
      setError("Upload an image before running detection.");
      return;
    }

    setLoading(true);
    setError("");
    setPrediction(null);

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("confidence", confidence.toString());
    formData.append("iou", iouThreshold.toString());

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "YOLO inference failed.");
      }

      setPrediction(data as PredictionResult);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not connect to the YOLO backend."
      );
    } finally {
      setLoading(false);
    }
  };

  const useSample = () => {
    if (imageUrlRef.current) {
      URL.revokeObjectURL(imageUrlRef.current);
      imageUrlRef.current = null;
    }

    setImage(SAMPLE_IMAGE);
    setUploaded(false);
    setSelectedFile(null);
    setPrediction(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const moveBox = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!drag) return;

    const rect = event.currentTarget.getBoundingClientRect();
    const x = clamp(((event.clientX - rect.left) / rect.width) * 100);
    const y = clamp(((event.clientY - rect.top) / rect.height) * 100);

    const setter = drag === "a" ? setA : setB;

    setter((v) => ({
      ...v,
      x: clamp(x - v.w / 2),
      y: clamp(y - v.h / 2),
    }));
  };

  const record = () =>
    setObservations((rows) => [
      ...rows,
      {
        image: uploaded ? "Uploaded image (demo boxes)" : "Street sample",
        confidence,
        iou: iouThreshold,
        raw: SAMPLE_BOXES.length,
        filtered: confident.length,
        final: finalBoxes.length,
      },
    ]);

  return (
    <main className="lab-shell yolo-shell">
      <header className="hero">
        <div>
          <p className="eyebrow">STAGE 5 · ARTIFICIAL INTELLIGENCE</p>
          <h1>YOLO Object Detection</h1>
          <p className="subtitle">
            Inspect real YOLO predictions, confidence filtering, IoU and
            non-maximum suppression.
          </p>
        </div>
        <span className="experiment-tag">AI-8 · ADVANCED</span>
      </header>

      <section className="control-panel yolo-controls">
        <div className="control-group">
          <label>
            Confidence threshold <strong>{confidence.toFixed(2)}</strong>
          </label>
          <input
            type="range"
            min="0.1"
            max="0.7"
            step="0.05"
            value={confidence}
            onChange={(e) => setConfidence(+e.target.value)}
          />
        </div>

        <div className="control-group">
          <label>
            NMS IoU threshold <strong>{iouThreshold.toFixed(2)}</strong>
          </label>
          <input
            type="range"
            min="0.1"
            max="0.9"
            step="0.05"
            value={iouThreshold}
            onChange={(e) => setIouThreshold(+e.target.value)}
          />
        </div>

        <div className="control-group yolo-check">
          <label>
            <input
              type="checkbox"
              checked={showGrid}
              onChange={(e) => setShowGrid(e.target.checked)}
            />
            Show YOLO grid
          </label>
        </div>

        <label className="button secondary upload-button">
          Upload image
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => onUpload(e.target.files?.[0])}
          />
        </label>

        <button className="button secondary" onClick={useSample}>
          Use sample
        </button>

        <button
          className="button primary"
          onClick={runInference}
          disabled={!selectedFile || loading}
        >
          {loading ? "Detecting..." : "Run YOLO detection"}
        </button>
      </section>

      {error && (
        <div
          role="alert"
          style={{
            padding: 14,
            margin: "12px 0",
            borderRadius: 8,
            background: "#7f1d1d22",
            color: "#dc7777",
          }}
        >
          {error}
        </div>
      )}

      {uploaded && (
        <section className="comparison-panel">
          <div className="panel-heading">
            <div>
              <h2>Actual YOLO inference</h2>
              <p>
                {prediction
                  ? "Original image compared with the model's annotated predictions."
                  : "Upload an image and run YOLO to see actual object detections."}
              </p>
            </div>
            {prediction && (
              <span className="experiment-tag">
                {prediction.detection_count} detections
              </span>
            )}
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
              gap: 20,
              marginTop: 18,
            }}
          >
            <div>
              <h3>Original image</h3>
              <img
                src={image}
                alt="Original uploaded image"
                style={{
                  display: "block",
                  width: "100%",
                  maxHeight: 480,
                  objectFit: "contain",
                  borderRadius: 10,
                  background: "#111827",
                }}
              />
            </div>

            <div>
              <h3>YOLO predictions</h3>
              {prediction ? (
                <img
                  src={prediction.annotated_image}
                  alt="YOLO annotated image with detected objects"
                  style={{
                    display: "block",
                    width: "100%",
                    maxHeight: 480,
                    objectFit: "contain",
                    borderRadius: 10,
                    background: "#111827",
                  }}
                />
              ) : (
                <div
                  style={{
                    minHeight: 200,
                    display: "grid",
                    placeItems: "center",
                    border: "1px dashed #64748b",
                    borderRadius: 10,
                    padding: 20,
                    textAlign: "center",
                  }}
                >
                  {loading
                    ? "Running YOLO inference..."
                    : "Your predicted image will appear here."}
                </div>
              )}
            </div>
          </div>

          {prediction && (
            <>
              <div
                className="yolo-stats"
                style={{ marginTop: 20 }}
              >
                <div className="metric">
                  <span>Detected objects</span>
                  <strong>{prediction.detection_count}</strong>
                </div>
                <div className="metric">
                  <span>Inference time</span>
                  <strong>{prediction.inference_ms} ms</strong>
                </div>
                <div className="metric">
                  <span>Image dimensions</span>
                  <strong>
                    {prediction.image_width} × {prediction.image_height}
                  </strong>
                </div>
              </div>

              <h3 style={{ marginTop: 24 }}>Actual detection results</h3>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Confidence</th>
                      <th>X1, Y1</th>
                      <th>X2, Y2</th>
                    </tr>
                  </thead>
                  <tbody>
                    {prediction.detections.map((detection, index) => (
                      <tr key={`${detection.class_id}-${index}`}>
                        <td>{detection.class_name}</td>
                        <td>
                          {(detection.confidence * 100).toFixed(2)}%
                        </td>
                        <td>
                          {detection.box.x1.toFixed(1)},{" "}
                          {detection.box.y1.toFixed(1)}
                        </td>
                        <td>
                          {detection.box.x2.toFixed(1)},{" "}
                          {detection.box.y2.toFixed(1)}
                        </td>
                      </tr>
                    ))}
                    {prediction.detections.length === 0 && (
                      <tr>
                        <td colSpan={4}>No objects detected.</td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>
      )}

      <div className="yolo-layout">
        <section className="board-panel">
          <div className="panel-heading">
            <div>
              <h2>Educational detection pipeline</h2>
              <p>
                Illustrative sample boxes for learning confidence filtering
                and NMS. These are separate from real model predictions.
              </p>
            </div>
            <span className="experiment-tag">
              {finalBoxes.length} final boxes
            </span>
          </div>

          <div className="yolo-image">
            <img src={SAMPLE_IMAGE} alt="Educational street sample" />
            {showGrid && (
              <div className="yolo-grid">
                {Array.from({ length: 49 }, (_, i) => (
                  <i key={i} />
                ))}
              </div>
            )}
            {SAMPLE_BOXES.map((box) => (
              <div
                key={box.id}
                className={`detect-box ${
                  finalBoxes.some((x) => x.id === box.id) ? "kept" : ""
                }`}
                style={{
                  left: `${box.x}%`,
                  top: `${box.y}%`,
                  width: `${box.w}%`,
                  height: `${box.h}%`,
                  borderColor: box.color,
                }}
              >
                <span style={{ background: box.color }}>
                  {box.className} {(box.score * 100).toFixed(0)}%
                </span>
              </div>
            ))}
          </div>

          <div className="legend">
            <span>
              <i style={{ background: "#35d6b2" }} /> Person
            </span>
            <span>
              <i style={{ background: "#f4bd5c" }} /> Car
            </span>
            <span>
              <i style={{ background: "#a78bfa" }} /> Traffic light
            </span>
            <span>Solid boxes = retained after NMS</span>
          </div>

          <div className="yolo-stats">
            <div className="metric">
              <span>Sample boxes</span>
              <strong>{SAMPLE_BOXES.length}</strong>
            </div>
            <div className="metric">
              <span>After confidence</span>
              <strong>{confident.length}</strong>
            </div>
            <div className="metric">
              <span>After NMS</span>
              <strong>{finalBoxes.length}</strong>
            </div>
          </div>
        </section>

        <aside className="side-column">
          <section className="stats-panel">
            <h2>Educational filtering stages</h2>
            <div className="detail-row">
              <span>Sample predictions</span>
              <strong>{SAMPLE_BOXES.length}</strong>
            </div>
            <div className="detail-row">
              <span>Confidence ≥ {confidence.toFixed(2)}</span>
              <strong>{confident.length}</strong>
            </div>
            <div className="detail-row">
              <span>After class-wise NMS</span>
              <strong>{finalBoxes.length}</strong>
            </div>
            <p className="muted">
              NMS sorts boxes by score within each class, keeps the
              highest-scoring box and removes boxes whose IoU with it is
              greater than the selected threshold.
            </p>
          </section>

          <section className="details-panel">
            <h2>Sample prediction scores</h2>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Score</th>
                    <th>Stage</th>
                  </tr>
                </thead>
                <tbody>
                  {SAMPLE_BOXES.map((box) => (
                    <tr key={box.id}>
                      <td>{box.className}</td>
                      <td>{(box.score * 100).toFixed(0)}%</td>
                      <td>
                        {!confident.includes(box)
                          ? "Filtered"
                          : finalBoxes.includes(box)
                            ? "Kept"
                            : "Suppressed"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </aside>
      </div>

      <section className="comparison-panel">
        <h2>Interactive IoU calculator</h2>
        <p>
          Drag either rectangle inside the area. IoU is calculated live from
          the two box coordinates.
        </p>

        <div
          className="iou-playground"
          onPointerMove={moveBox}
          onPointerUp={() => setDrag(null)}
          onPointerLeave={() => setDrag(null)}
        >
          <div
            className="iou-drag-box box-a"
            onPointerDown={(e) => {
              setDrag("a");
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            style={{
              left: `${a.x}%`,
              top: `${a.y}%`,
              width: `${a.w}%`,
              height: `${a.h}%`,
            }}
          >
            Box A
          </div>

          <div
            className="iou-drag-box box-b"
            onPointerDown={(e) => {
              setDrag("b");
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            style={{
              left: `${b.x}%`,
              top: `${b.y}%`,
              width: `${b.w}%`,
              height: `${b.h}%`,
            }}
          >
            Box B
          </div>
        </div>

        <div className="iou-readout">
          <span>Intersection over Union</span>
          <strong>{iou.toFixed(3)}</strong>
        </div>

        <div className="playback">
          <button
            className="button secondary"
            onClick={() => {
              setA({ x: 8, y: 12, w: 32, h: 30 });
              setB({ x: 62, y: 55, w: 28, h: 30 });
            }}
          >
            IoU ≈ 0
          </button>
          <button
            className="button secondary"
            onClick={() => {
              setA({ x: 12, y: 15, w: 34, h: 32 });
              setB({ x: 28, y: 27, w: 34, h: 32 });
            }}
          >
            Partial overlap
          </button>
          <button
            className="button secondary"
            onClick={() => {
              setA({ x: 25, y: 25, w: 35, h: 35 });
              setB({ x: 25, y: 25, w: 35, h: 35 });
            }}
          >
            IoU = 1
          </button>
        </div>
      </section>

      <section className="comparison-panel">
        <div className="panel-heading">
          <div>
            <h2>Observation table</h2>
            <p>
              Record the number of sample boxes at each educational pipeline
              stage.
            </p>
          </div>
          <button className="button primary" onClick={record}>
            Record current run
          </button>
        </div>

        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Image</th>
                <th>Confidence</th>
                <th>IoU</th>
                <th>Sample boxes</th>
                <th>After confidence</th>
                <th>After NMS</th>
              </tr>
            </thead>
            <tbody>
              {observations.map((r, i) => (
                <tr key={i}>
                  <td>{r.image}</td>
                  <td>{r.confidence.toFixed(2)}</td>
                  <td>{r.iou.toFixed(2)}</td>
                  <td>{r.raw}</td>
                  <td>{r.filtered}</td>
                  <td>{r.final}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="learning-panel">
        <h2>YOLO concepts</h2>
        <div className="learning-grid">
          <article>
            <h3>Grid prediction</h3>
            <p>
              The image is divided into an S × S grid. A cell containing an
              object's centre is responsible for predicting it.
            </p>
          </article>
          <article>
            <h3>Box confidence</h3>
            <p>
              Box confidence combines objectness and class probability.
              Confidence filtering removes boxes below the selected threshold.
            </p>
          </article>
          <article>
            <h3>IoU and NMS</h3>
            <p>
              IoU = area of intersection / area of union. NMS suppresses
              overlapping lower-scoring boxes class by class.
            </p>
          </article>
        </div>
      </section>
    </main>
  );
}
