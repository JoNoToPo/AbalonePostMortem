// Light or dark colours: the system's setting until the visitor picks one with the button.
// Loaded in <head> so the page never flashes in the wrong colours.
"use strict";
(() => {
  const KEY = "abalone-theme";
  const system = matchMedia("(prefers-color-scheme: dark)");
  let choice = null;
  try { choice = localStorage.getItem(KEY); } catch { /* storage blocked: the choice lasts until the page closes */ }

  const apply = () => {
    const theme = choice || (system.matches ? "dark" : "light");
    document.documentElement.dataset.theme = theme;
    const button = document.getElementById("theme");
    if (button) button.textContent = theme === "dark" ? "Light mode" : "Dark mode";
  };
  apply();
  system.addEventListener("change", apply);
  document.addEventListener("DOMContentLoaded", () => {
    apply();
    document.getElementById("theme").addEventListener("click", () => {
      choice = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      try { localStorage.setItem(KEY, choice); } catch { /* as above */ }
      apply();
    });
  });
})();
