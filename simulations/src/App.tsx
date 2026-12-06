
import { useState } from "react";
import SearchVisualizer from "./experiments/SearchVisualizer";
import QLearningVisualizer from "./experiments/QLearningVisualizer";
import OcrVisualizer from "./experiments/OcrVisualizer";
import YoloVisualizer from "./experiments/YoloVisualizer";

export default function App() {
  const [experiment, setExperiment] = useState<
    "AI-1" | "AI-5" | "AI-6" | "AI-8"
  >("AI-1");

  return (
    <>
      <nav className="experiment-nav">
        <span>SPIT VIRTUAL LAB</span>
        <div>
          <button
            className={experiment === "AI-1" ? "active" : ""}
            onClick={() => setExperiment("AI-1")}
          >
            AI-1 · Search
          </button>

          <button
            className={experiment === "AI-5" ? "active" : ""}
            onClick={() => setExperiment("AI-5")}
          >
            AI-5 · Q-Learning
          </button>

          <button
            className={experiment === "AI-6" ? "active" : ""}
            onClick={() => setExperiment("AI-6")}
          >
            AI-6 · OCR
          </button>

          <button
            className={experiment === "AI-8" ? "active" : ""}
            onClick={() => setExperiment("AI-8")}
          >
            AI-8 · YOLO
          </button>
        </div>
      </nav>

      {experiment === "AI-1" ? (
        <SearchVisualizer />
      ) : experiment === "AI-5" ? (
        <QLearningVisualizer />
      ) : experiment === "AI-6" ? (
        <OcrVisualizer />
      ) : (
        <YoloVisualizer />
      )}
    </>
  );
}
