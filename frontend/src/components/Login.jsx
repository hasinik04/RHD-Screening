
import React, { useState } from "react";
import { HeartPulse, Mail, Lock, User, Eye, EyeOff, LogIn } from "lucide-react";
import "./Login.css";

const API = "/api/auth";

export default function Login({ onLogin, resetToken, onResetComplete, onResetCancel }) {
  const [forgot, setForgot] = useState(false);
  const [confirmPassword, setConfirmPassword] = useState("");
  const resetting = Boolean(resetToken);
  const [register, setRegister] = useState(false);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setMessage("");
    if (resetting && password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    setLoading(true);

    try {
      const response = await fetch(
        `${API}/${resetting ? "reset-password" : forgot ? "forgot-password" : register ? "register" : "login"}`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify(
            resetting
              ? { token: resetToken, password }
              : forgot
              ? { email }
              : register
              ? { name, email, password }
              : { email, password }
          )
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Please check your details."
        );
      }

      if (resetting) {
        setPassword("");
        setConfirmPassword("");
        setShowPassword(false);
        setMessage(data.message);
        onResetComplete();
      } else if (forgot) {
        setMessage(data.message);
      } else if (register) {
        setRegister(false);
        setPassword("");
        setMessage("Account created successfully. Please sign in.");
      } else {
        onLogin(data);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="rhd-login-page">
      <div className="rhd-login-container">

        <div className="rhd-login-brand">
          <div className="rhd-brand-icon">
            <HeartPulse size={30} />
          </div>
          <div>
            <h2>RHD Screening</h2>
            <p>Valve-Focused Rheumatic Heart Disease Screening from Echocardiograms</p>
            <p className="rhd-research-label">Research Prototype &bull; SimCLR + Grad-CAM</p>
          </div>
        </div>

        <form className="rhd-login-card" onSubmit={handleSubmit}>
          {register && <h1>Create Account</h1>}
          {forgot && <h1>Forgot Password</h1>}
          {resetting && <h1>Reset Password</h1>}

          {forgot && (
            <p className="rhd-login-subtitle">
              Enter your registered email address to receive a secure password reset link.
            </p>
          )}

          {resetting && (
            <p className="rhd-login-subtitle">
              Create a new password with at least 8 characters.
            </p>
          )}

          {register && (
            <div className="rhd-field">
              <label htmlFor="rhd-name">Full Name</label>
              <div className="rhd-input">
                <User size={19} />
                <input
                  id="rhd-name"
                  type="text"
                  placeholder="Enter your full name"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  required
                />
              </div>
            </div>
          )}

          {!resetting && (
          <div className="rhd-field">
            <label htmlFor="rhd-email">Email Address</label>
            <div className="rhd-input">
              <Mail size={19} />
              <input
                id="rhd-email"
                type="email"
                placeholder="Enter your email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                autoComplete="email"
                required
              />
            </div>
          </div>

          )}

          {!forgot && (
          <div className="rhd-field">
            <label htmlFor="rhd-password">
              {resetting ? "New Password" : "Password"}
            </label>
            <div className="rhd-input">
              <Lock size={19} />
              <input
                id="rhd-password"
                type={showPassword ? "text" : "password"}
                placeholder="Enter your password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete={register || resetting ? "new-password" : "current-password"}
                minLength={register || resetting ? 8 : undefined}
                maxLength={128}
                required
              />
              <button
                type="button"
                className="rhd-eye"
                aria-label={showPassword ? "Hide password" : "Show password"}
                onClick={() => setShowPassword(!showPassword)}
              >
                {showPassword ? <EyeOff size={19} /> : <Eye size={19} />}
              </button>
            </div>
          </div>

          )}

          {resetting && (
            <div className="rhd-field">
              <label htmlFor="rhd-confirm-password">Confirm Password</label>
              <div className="rhd-input">
                <Lock size={19} />
                <input
                  id="rhd-confirm-password"
                  type={showPassword ? "text" : "password"}
                  placeholder="Confirm your new password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  autoComplete="new-password"
                  minLength={8}
                  maxLength={128}
                  required
                />
              </div>
            </div>
          )}

          {!register && !forgot && !resetting && (
            <div className="rhd-forgot-row">
              <button
                type="button"
                className="rhd-forgot-link"
                disabled={loading}
                onClick={() => {
                  setForgot(true);
                  setPassword("");
                  setShowPassword(false);
                  setError("");
                  setMessage("");
                }}
              >
                Forgot Password?
              </button>
            </div>
          )}

          {error && <div className="rhd-error" role="alert">{error}</div>}
          {message && <div className="rhd-success" role="status">{message}</div>}

          <button
            type="submit"
            className="rhd-signin"
            disabled={loading}
          >
            <LogIn size={19} />
            {loading
              ? "Please wait..."
              : resetting
              ? "Reset Password"
              : forgot
              ? "Send Reset Link"
              : register
              ? "Create Account"
              : "Login"}
          </button>

          <div className="rhd-divider"></div>

          {forgot || resetting ? (
            <button
              type="button"
              className="rhd-switch"
              disabled={loading}
              onClick={() => {
                setForgot(false);
                setRegister(false);
                setError("");
                setMessage("");
                setPassword("");
                setConfirmPassword("");
                setShowPassword(false);
                if (resetting) onResetCancel();
              }}
            >
              Back to Login
            </button>
          ) : (
          <div className="rhd-account-row">
            <p className="rhd-switch-text">
            {register
              ? "Already have an account?"
              : "Don't have an account?"}
          </p>

          <button
            type="button"
            className="rhd-switch"
            disabled={loading}
            onClick={() => {
              setRegister(!register);
              setError("");
              setMessage("");
              setPassword("");
            }}
          >
            {register ? "Back to Sign In" : "Create Account"}
          </button>
        </div>
        )}
        </form>

        <p className="rhd-login-footer">
          For Research Use Only &bull; Not for Clinical Diagnosis
        </p>
      </div>
    </main>
  );
}






