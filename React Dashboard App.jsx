import { useEffect, useRef, useState } from "react";

function App() {
  const [datasource, setDatasource] = useState("synthetic");
  const [patientId, setPatientId] = useState("tachycardia_patient");
  const [latest, setLatest] = useState(null);
  const [feed, setFeed] = useState([]);
  const [isRunning, setIsRunning] = useState(false);
  const [status, setStatus] = useState("Idle");
  const [error, setError] = useState("");

  const lastSeenKey = useRef(null);

  const patientOptions = {
    synthetic: [
      "tachycardia_patient",
      "synthetic108",
    ],
    pamap2: [
      "subject101",
      "subject102",
      "subject103",
      "subject104",
      "subject105",
      "subject106",
      "subject107",
      "subject108",
      "subject109",
    ],
  };

  useEffect(() => {
    const firstPatient = patientOptions[datasource][0];
    setPatientId(firstPatient);
  }, [datasource]);

  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const res = await fetch("http://localhost:5678/webhook/rpm-status");
        if (!res.ok) {
          setError(`rpm-status failed: ${res.status}`);
          return;
        }

        const data = await res.json();
        console.log("rpm-status raw:", data);

        const item = data.latest ?? data?.data?.[0]?.latest ?? null;
        console.log("rpm-status latest:", item);

        if (!item) {
          setError("No latest item returned");
          return;
        }

        setError("");
        setLatest(item);

        const uniqueKey =
          item.stream_step ??
          item.step_number ??
          `${item.patient_id}-${item.summary}-${item.recommendation}`;

        console.log("uniqueKey:", uniqueKey, "lastSeen:", lastSeenKey.current);

        if (uniqueKey !== lastSeenKey.current) {
          setFeed((prev) => [item, ...prev].slice(0, 50));
          lastSeenKey.current = uniqueKey;
        }

        if (item.stream_complete) {
          setIsRunning(false);
          setStatus("Completed");
        }
      } catch (err) {
        console.error(err);
        setError(`Fetch error: ${err.message}`);
      }
    }, 1500);

    return () => clearInterval(interval);
  }, []);

  const startMonitoring = async () => {
    try {
      setError("");
      setStatus("Starting...");
      setIsRunning(true);
      setFeed([]);
      setLatest(null);
      lastSeenKey.current = "__reset__";

      const res = await fetch("http://localhost:5678/webhook/start-rpm", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          datasource,
          patient_id: patientId,
        }),
      });

      if (!res.ok) {
        throw new Error(`Failed to start workflow: ${res.status}`);
      }

      setStatus(`Running: ${patientId}`);
    } catch (err) {
      setError(err.message || "Failed to start");
      setIsRunning(false);
      setStatus("Failed");
    }
  };

  const getLevelColor = (level) => {
    if (level === "HIGH") return "#dc2626";
    if (level === "MEDIUM") return "#f59e0b";
    if (level === "LOW") return "#16a34a";
    return "#6b7280";
  };

  const indicatorStyle = (level) => ({
    background: getLevelColor(level),
    color: "white",
    padding: "20px",
    borderRadius: "14px",
    minWidth: "140px",
    textAlign: "center",
    boxShadow: "0 8px 24px rgba(0,0,0,0.18)",
  });

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#0b1020",
        color: "white",
        fontFamily: "Arial, sans-serif",
        padding: "32px",
      }}
    >
      <div style={{ maxWidth: "1200px", margin: "0 auto" }}>
        <h1 style={{ textAlign: "center", fontSize: "58px", marginBottom: "20px" }}>
          RPM Dashboard
        </h1>

        <div
          style={{
            display: "flex",
            gap: "12px",
            alignItems: "center",
            justifyContent: "center",
            flexWrap: "wrap",
            marginBottom: "24px",
          }}
        >
          <select
            value={datasource}
            onChange={(e) => setDatasource(e.target.value)}
            disabled={isRunning}
            style={{
              padding: "10px 14px",
              borderRadius: "10px",
              fontSize: "16px",
            }}
          >
            <option value="synthetic">Synthetic</option>
            <option value="pamap2">PAMAP2</option>
          </select>

          <select
            value={patientId}
            onChange={(e) => setPatientId(e.target.value)}
            disabled={isRunning}
            style={{
              padding: "10px 14px",
              borderRadius: "10px",
              fontSize: "16px",
            }}
          >
            {patientOptions[datasource].map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>

          <button
            onClick={startMonitoring}
            disabled={isRunning}
            style={{
              padding: "10px 18px",
              borderRadius: "10px",
              border: "none",
              background: isRunning ? "#4b5563" : "#2563eb",
              color: "white",
              cursor: isRunning ? "not-allowed" : "pointer",
              fontSize: "16px",
            }}
          >
            {isRunning ? "Running..." : "Start Monitoring"}
          </button>
        </div>

        <div style={{ textAlign: "center", marginBottom: "12px", color: "#cbd5e1" }}>
          Status: {status}
        </div>


{latest && (
  <div
    style={{
      display: "flex",
      justifyContent: "center",
      gap: "30px",
      marginBottom: "20px",
      fontSize: "18px",
    }}
  >
    <div>
      <strong>Heart Rate:</strong>{" "}
      {latest.heart_rate != null ? `${latest.heart_rate.toFixed(1)} bpm` : "--"}
    </div>

    <div>
      <strong>Activity:</strong>{" "}
      {latest.activity_level ?? "--"}
    </div>
  </div>
)}

        {error && (
          <div
            style={{
              maxWidth: "700px",
              margin: "0 auto 20px auto",
              background: "#7f1d1d",
              color: "#fecaca",
              padding: "12px 16px",
              borderRadius: "10px",
              textAlign: "center",
            }}
          >
            {error}
          </div>
        )}

        <div
          style={{
            display: "flex",
            gap: "16px",
            justifyContent: "center",
            flexWrap: "wrap",
            marginBottom: "36px",
          }}
        >
          <div style={indicatorStyle(latest?.risk_level_6h)}>
            <div style={{ fontSize: "18px", marginBottom: "8px" }}>6h</div>
            <div style={{ fontSize: "28px", fontWeight: "bold" }}>
              {latest?.risk_level_6h ?? "--"}
            </div>
            <div style={{ fontSize: "13px", marginTop: "6px" }}>
              {latest?.risk_6h != null ? latest.risk_6h.toFixed(3) : "--"}
            </div>
          </div>

          <div style={indicatorStyle(latest?.risk_level_12h)}>
            <div style={{ fontSize: "18px", marginBottom: "8px" }}>12h</div>
            <div style={{ fontSize: "28px", fontWeight: "bold" }}>
              {latest?.risk_level_12h ?? "--"}
            </div>
            <div style={{ fontSize: "13px", marginTop: "6px" }}>
              {latest?.risk_12h != null ? latest.risk_12h.toFixed(3) : "--"}
            </div>
          </div>

          <div style={indicatorStyle(latest?.risk_level_24h)}>
            <div style={{ fontSize: "18px", marginBottom: "8px" }}>24h</div>
            <div style={{ fontSize: "28px", fontWeight: "bold" }}>
              {latest?.risk_level_24h ?? "--"}
            </div>
            <div style={{ fontSize: "13px", marginTop: "6px" }}>
              {latest?.risk_24h != null ? latest.risk_24h.toFixed(3) : "--"}
            </div>
          </div>

          <div style={indicatorStyle(latest?.risk_level_48h)}>
            <div style={{ fontSize: "18px", marginBottom: "8px" }}>48h</div>
            <div style={{ fontSize: "28px", fontWeight: "bold" }}>
              {latest?.risk_level_48h ?? "--"}
            </div>
            <div style={{ fontSize: "13px", marginTop: "6px" }}>
              {latest?.risk_48h != null ? latest.risk_48h.toFixed(3) : "--"}
            </div>
          </div>
        </div>

        <h2 style={{ textAlign: "center", marginBottom: "18px" }}>Live Feed</h2>

        <div style={{ maxWidth: "900px", margin: "0 auto" }}>
          {feed.length === 0 && (
            <div style={{ textAlign: "left", color: "#94a3b8" }}>
              No events yet.
            </div>
          )}

          {feed.map((item, index) => (
            <div
              key={`${item.stream_step || item.step_number || index}-${index}`}
              style={{
                background: "#111827",
                border: "1px solid #1f2937",
                borderRadius: "14px",
                padding: "16px",
                marginBottom: "14px",
                boxShadow: "0 8px 18px rgba(0,0,0,0.18)",
                textAlign: "left",
              }}
            >
              <div style={{ marginBottom: "10px", color: "#93c5fd" }}>
                Patient: {item.patient_id} | Stage: {item.stage} | Step:{" "}
                {item.stream_step ?? item.step_number ?? "--"}
              </div>

              <div style={{ marginBottom: "8px" }}>
                <strong>Summary:</strong> {item.summary}
              </div>

              <div style={{ marginBottom: "8px" }}>
                <strong>Recommendation:</strong> {item.recommendation}
              </div>

              <div style={{ marginBottom: "8px" }}>
                <strong>Action:</strong> {item.contact_target}
              </div>

              <div style={{ marginBottom: "8px" }}>
                <strong>Urgency:</strong> {item.urgency}
              </div>

              <div style={{ marginBottom: "8px" }}>
                <strong>Routing Reason:</strong> {item.routing_reason}
              </div>
              <div style={{ marginTop: "8px", fontSize: "14px", color: "#cbd5e1" }}>
  <strong>Risk:</strong>{" "}
  6h: {item.risk_level_6h ?? "--"} ({item.risk_6h != null ? item.risk_6h.toFixed(3) : "--"}) |{" "}
  12h: {item.risk_level_12h ?? "--"} ({item.risk_12h != null ? item.risk_12h.toFixed(3) : "--"}) |{" "}
  24h: {item.risk_level_24h ?? "--"} ({item.risk_24h != null ? item.risk_24h.toFixed(3) : "--"}) |{" "}
  48h: {item.risk_level_48h ?? "--"} ({item.risk_48h != null ? item.risk_48h.toFixed(3) : "--"})
</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default App;