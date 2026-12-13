import { useEffect, useState } from "react";
import { fetchHealth } from "./api";
import { ApiMonitorPage } from "./pages/ApiMonitorPage";
import { CorrectionStudioPage } from "./pages/CorrectionStudioPage";
import { DatasetManagerPage } from "./pages/DatasetManagerPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { ModelsPage } from "./pages/ModelsPage";
import { PlaygroundPage } from "./pages/PlaygroundPage";
import { TrainingPage } from "./pages/TrainingPage";

type TabKey =
  | "playground"
  | "correction"
  | "datasets"
  | "training"
  | "evaluation"
  | "api"
  | "models";

const NAV_ITEMS: Array<{ key: TabKey; label: string }> = [
  { key: "playground", label: "OCR Playground" },
  { key: "correction", label: "Correction Studio" },
  { key: "datasets", label: "Dataset Manager" },
  { key: "training", label: "Model Training" },
  { key: "evaluation", label: "Evaluation Dashboard" },
  { key: "api", label: "API Monitor" },
  { key: "models", label: "Model Management" },
];

export function App() {
  const [tab, setTab] = useState<TabKey>("playground");
  const [offline, setOffline] = useState<boolean | null>(null);

  useEffect(() => {
    fetchHealth()
      .then((h) => setOffline(Boolean(h.offline_mode)))
      .catch(() => setOffline(null));
  }, [tab]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <h1>Bangla HTR Studio</h1>
          <p>Adaptive Hybrid Handwriting OCR</p>
        </div>
        {NAV_ITEMS.map((item) => (
          <button
            key={item.key}
            className={`nav-btn ${tab === item.key ? "active" : ""}`}
            onClick={() => setTab(item.key)}
          >
            {item.label}
          </button>
        ))}
        <div className="sidebar-footer">
          <div>Primary Engine: Orus-OCR (Local)</div>
          <div>
            Mode: {offline === null ? "Checking API..." : offline ? "Offline Only" : "Local-First Hybrid"}
          </div>
        </div>
      </aside>
      <main className="main-area">
        {tab === "playground" && <PlaygroundPage />}
        {tab === "correction" && <CorrectionStudioPage />}
        {tab === "datasets" && <DatasetManagerPage />}
        {tab === "training" && <TrainingPage />}
        {tab === "evaluation" && <EvaluationPage />}
        {tab === "api" && <ApiMonitorPage />}
        {tab === "models" && <ModelsPage />}
      </main>
    </div>
  );
}

export default App;
