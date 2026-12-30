import React, { useEffect, useState } from "react";
import Login from "./Login";
import App from "../App";

const API = "/api/auth";

export default function AuthGateway() {
  const [resetToken, setResetToken] = useState(
    () => new URLSearchParams(window.location.hash.slice(1)).get("reset") || ""
  );

  useEffect(() => {
    function captureResetLink() {
      const params = new URLSearchParams(window.location.hash.slice(1));

      if (params.has("reset")) {
        setResetToken(params.get("reset") || "");
        window.history.replaceState(
          window.history.state,
          "",
          window.location.pathname + window.location.search
        );
      }
    }

    captureResetLink();
    window.addEventListener("hashchange", captureResetLink);
    return () => window.removeEventListener("hashchange", captureResetLink);
  }, []);
  const [token, setToken] = useState(
    () => sessionStorage.getItem("rhd_token")
  );

  const [user, setUser] = useState(null);
  const [checking, setChecking] = useState(true);
  const [connectionError, setConnectionError] = useState(false);

  useEffect(() => {
    if (!token) {
      setChecking(false);
      return;
    }

    let active = true;
    let verifying = false;

    function expireSession() {
      if (!active) return;

      if (sessionStorage.getItem("rhd_token") !== token) return;

      sessionStorage.removeItem("rhd_workspace");
      sessionStorage.removeItem("rhd_token");
      sessionStorage.removeItem("token");
      sessionStorage.removeItem("user");

      setToken(null);
      setUser(null);
      setChecking(false);
      setConnectionError(false);

      alert("Your session has expired or is no longer valid. Please log in again.");
    }

    function handleExpired(event) {
      if (event.detail?.token === token) {
        expireSession();
      }
    }

    async function verifySession() {
      if (!active || verifying) return;

      verifying = true;

      try {
        const response = await fetch(`${API}/me`, {
          credentials: "same-origin",
          cache: "no-store",
          headers: {
            Authorization: `Bearer ${token}`
          }
        });

        if (response.status === 401) {
          expireSession();
          return;
        }

        if (!response.ok) {
          throw new Error("Session verification unavailable");
        }

        const data = await response.json();

        if (active) {
          setUser(data.user || data);
          setConnectionError(false);
        }
      } catch {
        if (active) {
          setConnectionError(true);
        }
      } finally {
        verifying = false;
        if (active) setChecking(false);
      }
    }

    function handleVisibility() {
      if (document.visibilityState === "visible") {
        verifySession();
      }
    }

    window.addEventListener("rhd:session-expired", handleExpired);
    window.addEventListener("online", verifySession);
    document.addEventListener("visibilitychange", handleVisibility);

    verifySession();

    const timer = window.setInterval(verifySession, 30000);

    return () => {
      active = false;
      window.clearInterval(timer);
      window.removeEventListener("rhd:session-expired", handleExpired);
      window.removeEventListener("online", verifySession);
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [token]);

  function handleLogin(data) {
    sessionStorage.setItem("rhd_token", data.access_token);
    setConnectionError(false);
    setChecking(true);
    setToken(data.access_token);
    setUser(data.user);
  }

  async function handleLogout() {
    try {
      const response = await fetch(`${API}/logout`, {
        method: "POST",
        credentials: "same-origin",
        headers: {
          Authorization: `Bearer ${token}`
        }
      });

      if (!response.ok) {
        throw new Error("Logout failed");
      }

      sessionStorage.removeItem("rhd_workspace");
      sessionStorage.removeItem("rhd_token");
      sessionStorage.removeItem("token");
      sessionStorage.removeItem("user");

      setToken(null);
      setUser(null);
      setConnectionError(false);
    } catch {
      alert("Unable to log out. Please try again.");
    }
  }

  function handleResetComplete() {
    sessionStorage.removeItem("rhd_workspace");
    sessionStorage.removeItem("rhd_token");
    sessionStorage.removeItem("token");
    sessionStorage.removeItem("user");

    setToken(null);
    setUser(null);
    setChecking(false);
    setConnectionError(false);
    setResetToken("");
  }

  if (resetToken) {
    return (
      <Login
        onLogin={handleLogin}
        resetToken={resetToken}
        onResetComplete={handleResetComplete}
        onResetCancel={() => setResetToken("")}
      />
    );
  }

  if (checking || (token && !user && connectionError)) {
    return (
      <div style={{
        minHeight: "100vh",
        display: "grid",
        placeItems: "center",
        background: "#edf6fc",
        color: "#0d9488"
      }}>
        <div style={{ textAlign: "center", padding: "24px" }}>
          {connectionError ? (
            <>
              <p>Unable to connect to the server.</p>
              <p>Your session will be checked automatically.</p>
              <button onClick={() => window.location.reload()}>
                Retry connection
              </button>
            </>
          ) : (
            "Loading RHD Screening AI..."
          )}
        </div>
      </div>
    );
  }

  if (!token || !user) {
    return <Login onLogin={handleLogin} />;
  }

  return (
    <App
      user={user}
      onLogout={handleLogout}
    />
  );
}
