// AnuLM site: the small-screen menu. Nothing else runs; no storage, no network.
// The page works without this file: the menu is then the plain list in the header.
(function () {
  "use strict";
  var btn = document.querySelector(".menu-btn");
  var links = document.getElementById("nav-links");
  if (!btn || !links) return;
  function setMenu(open) {
    links.classList.toggle("open", open);
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    btn.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  }
  btn.addEventListener("click", function () {
    setMenu(btn.getAttribute("aria-expanded") !== "true");
  });
  links.addEventListener("click", function (e) {
    if (e.target.closest("a")) setMenu(false);
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && links.classList.contains("open")) { setMenu(false); btn.focus(); }
  });
})();
