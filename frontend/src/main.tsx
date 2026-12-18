import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import "./index.css";

// The site used hash routes before the move to BrowserRouter. Keep old links
// and OAuth callbacks working by rewriting `/#/pricing?auth=ok` to
// `/pricing?auth=ok` before React mounts.
if (window.location.hash.startsWith("#/")) {
  const target = window.location.hash.slice(1);
  window.history.replaceState(null, "", target);
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </React.StrictMode>,
);
