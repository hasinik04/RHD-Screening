
import React, { useEffect, useRef, useState } from "react";
import {
  UserRound,
  ChevronUp,
  ChevronDown,
  Sun,
  Moon,
  Monitor,
  LogOut,
  CircleHelp,
  X
} from "lucide-react";

export default function ProfileMenu({ user, onLogout }) {
  const [open, setOpen] = useState(false);
  const [showProfile, setShowProfile] = useState(false);
  const [showHelp, setShowHelp] = useState(false);
  const menuRef = useRef(null);

  const [theme, setTheme] = useState(
    () => localStorage.getItem("rhd_theme") || "light"
  );

  const name = user?.name || "Research User";
  const email = user?.email || "";

  const initials = name
    .trim()
    .split(/\s+/)
    .slice(0, 2)
    .map((word) => word[0])
    .join("")
    .toUpperCase();

  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");

    function applyTheme() {
      const selected =
        theme === "system"
          ? media.matches ? "dark" : "light"
          : theme;

      document.documentElement.dataset.theme = selected;
      localStorage.setItem("rhd_theme", theme);
    }

    applyTheme();
    media.addEventListener("change", applyTheme);

    return () => {
      media.removeEventListener("change", applyTheme);
      delete document.documentElement.dataset.theme;
    };
  }, [theme]);

  useEffect(() => {
    function closeOutside(event) {
      if (
        menuRef.current &&
        !menuRef.current.contains(event.target)
      ) {
        setOpen(false);
      }
    }

    function closeOnEscape(event) {
      if (event.key === "Escape") {
        setOpen(false);
        setShowProfile(false);
        setShowHelp(false);
      }
    }

    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("keydown", closeOnEscape);

    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, []);

  return (
    <div className="profile-section" ref={menuRef}>
      {open && (
        <div className="profile-dropdown">

          <div className="profile-menu-header">
            <strong>{name}</strong>
            <small>{email}</small>
          </div>

          <button
            type="button"
            className="profile-menu-item"
            onClick={() => {
              setShowProfile(!showProfile);
              setShowHelp(false);
            }}
          >
            <UserRound size={17} />
            My Profile
          </button>

          {showProfile && (
            <div className="profile-details">
              <small>Full Name</small>
              <strong>{name}</strong>
              <small>Email Address</small>
              <span>{email}</span>
              <small>Account Type</small>
              <span>Research User</span>
            </div>
          )}

          <div className="profile-divider" />

          <div className="profile-menu-label">
            Appearance
          </div>

          <div className="profile-theme-options">
            {[
              { id: "light", label: "Light", icon: Sun },
              { id: "dark", label: "Dark", icon: Moon },
              { id: "system", label: "System", icon: Monitor }
            ].map(({ id, label, icon: Icon }) => (
              <button
                type="button"
                key={id}
                aria-pressed={theme === id}
                className={`profile-theme-btn ${
                  theme === id ? "selected" : ""
                }`}
                onClick={() => setTheme(id)}
              >
                <Icon size={17} />
                {label}
              </button>
            ))}
          </div>

          <div className="profile-divider" />

          <button
            type="button"
            className="profile-menu-item"
            onClick={() => {
              setShowHelp(!showHelp);
              setShowProfile(false);
            }}
          >
            <CircleHelp size={17} />
            Help & Support
          </button>

          {showHelp && (
            <div className="profile-details">
              <strong>Using RHD Screening AI</strong>
              <span>
                Open Echocardiogram Analysis to begin.
                Use the research modules to explore
                preprocessing, Grad-CAM and reports.
              </span>
              <small>
                Academic research only. Not a medical diagnosis.
              </small>
            </div>
          )}

          <div className="profile-divider" />

          <button
            type="button"
            className="profile-menu-item profile-logout"
            onClick={onLogout}
          >
            <LogOut size={17} />
            Logout
          </button>
        </div>
      )}

      <button
        type="button"
        className="profile-trigger"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <div className="profile-avatar">
          {initials}
        </div>

        <div className="profile-user-info">
          <strong>{name}</strong>
          <small>Research User</small>
        </div>

        {open
          ? <ChevronDown size={17} />
          : <ChevronUp size={17} />
        }
      </button>
    </div>
  );
}
