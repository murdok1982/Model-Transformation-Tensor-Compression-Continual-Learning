import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/Dashboard";
import { ModelsPage } from "./pages/Models";
import { AblationPage } from "./pages/Ablation";
import { CompressionPage } from "./pages/Compression";
import { ContinualPage } from "./pages/Continual";
import { EvaluationPage } from "./pages/Evaluation";
import { InferencePage } from "./pages/Inference";
import { ArtifactsPage } from "./pages/Artifacts";
import { SettingsPage } from "./pages/Settings";
import { PipelinePage } from "./pages/Pipeline";
import "./styles/global.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<DashboardPage />} />
          <Route path="models" element={<ModelsPage />} />
          <Route path="pipeline" element={<PipelinePage />} />
          <Route path="ablation" element={<AblationPage />} />
          <Route path="compression" element={<CompressionPage />} />
          <Route path="continual" element={<ContinualPage />} />
          <Route path="evaluation" element={<EvaluationPage />} />
          <Route path="inference" element={<InferencePage />} />
          <Route path="artifacts" element={<ArtifactsPage />} />
          <Route path="settings" element={<SettingsPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
