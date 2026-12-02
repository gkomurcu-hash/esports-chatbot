// OC Esports chatbot — Express server.
// Serves the Vue build output (frontend/dist) and forwards /api requests to the Python API (port 8000).
// Run (from the project root):  node server.js   ->  http://localhost:3000
// The Python API must be running first:  uvicorn api:app --port 8000

const express = require("express");
const path = require("path");

const app = express();
const PORT = 3000;
const API_URL = "http://localhost:8000";

app.use(express.json());
app.use(express.static(path.join(__dirname, "frontend", "dist")));

app.post("/api/chat", async (req, res) => {
  try {
    const r = await fetch(`${API_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req.body),
    });
    const data = await r.json();
    res.status(r.status).json(data);
  } catch (e) {
    res.status(502).json({
      answer: "Could not reach the Python API. Is uvicorn running? (port 8000)",
      sources: [],
    });
  }
});

app.get("/api/health", async (req, res) => {
  try {
    const r = await fetch(`${API_URL}/health`);
    res.status(r.status).json(await r.json());
  } catch (e) {
    res.status(502).json({ status: "api-down" });
  }
});

// SPA fallback: every route that is not an API or static file returns index.html
app.use((req, res) => {
  res.sendFile(path.join(__dirname, "frontend", "dist", "index.html"));
});

app.listen(PORT, () => console.log(`Site running: http://localhost:${PORT}`));
